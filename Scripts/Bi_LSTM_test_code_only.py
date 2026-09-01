# =========================================================
# BiLSTM / Test Method Code Only
# Test Smell Detection - LOPO Evaluation
# PyTorch GPU version
# =========================================================

import os
import re
import json
import random
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    accuracy_score,
    precision_recall_fscore_support
)

# =========================================================
# CONFIG
# =========================================================

LABEL_COLS = [
    "EagerTest",
    "MysteryGuest",
    "ResourceOptimism",
    "TestRedundancy"
]

SOURCE_TEXT_COL = "joint_test_prod_code"
TEXT_COL = "test_code_only"
REPO_COL = "repo_key"

MAX_LEN = 512
MAX_VOCAB_SIZE = 50000
MIN_FREQ = 2

BATCH_SIZE = 16
EMBED_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.35

EPOCHS = 20
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 4

USE_POS_WEIGHT = True
MAX_POS_WEIGHT = 3.0
USE_SAMPLER = True

MIN_TOKEN_LEN = 10
MAX_RAW_TOKEN_LEN = 3000

SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# SEED
# =========================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


set_seed(SEED)


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def extract_test_method_code(joint_text):
    """Extract only test-method code and exclude test name/production context."""
    if pd.isna(joint_text):
        return ""

    text = str(joint_text)

    # Current format:
    # [TEST_METHOD_CODE] ... [PRODUCTION_CONTEXT]
    match = re.search(
        r"\[TEST_METHOD_CODE\]\s*(.*?)(?=\s*\[PRODUCTION_CONTEXT\]|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    # Legacy format:
    # [TEST_CODE] ... [PRODUCTION_CODE]
    match = re.search(
        r"\[TEST_CODE\]\s*(.*?)(?=\s*\[PRODUCTION_CODE\]|\Z)",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if match:
        return match.group(1).strip()

    # Returning an empty string prevents accidental use of production code.
    return ""

def clean_code_text(text):
    if pd.isna(text):
        return ""

    text = str(text)

    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    text = re.sub(r"//.*", " ", text)

    text = re.sub(r'"(?:\\.|[^"\\])*"', " <STR> ", text)
    text = re.sub(r"'(?:\\.|[^'\\])'", " <CHAR> ", text)
    text = re.sub(r"\b\d+(\.\d+)?\b", " <NUM> ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def simple_code_tokenizer(text):
    if pd.isna(text):
        return []

    text = str(text)

    tokens = re.findall(
        r"<STR>|<NUM>|<CHAR>|"
        r"@[A-Za-z_][A-Za-z_0-9]*|"
        r"[A-Za-z_][A-Za-z_0-9]*|"
        r"==|!=|<=|>=|&&|\|\||::|->|"
        r"[{}()\[\].,;:+\-*/%=<>!&|]",
        text
    )

    return tokens


def build_vocab(texts, max_vocab_size=50000, min_freq=2):
    counter = Counter()

    for text in texts:
        counter.update(simple_code_tokenizer(text))

    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for token, freq in counter.most_common(max_vocab_size):
        if freq < min_freq:
            continue

        if token not in vocab:
            vocab[token] = len(vocab)

    return vocab


def encode_text(text, vocab, max_len=512):
    tokens = simple_code_tokenizer(text)

    ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens[:max_len]
    ]

    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))

    return ids


# =========================================================
# DATA PREPROCESSING
# =========================================================

def preprocess_dataframe(df):
    df = df.copy()

    required_cols = [SOURCE_TEXT_COL, REPO_COL] + LABEL_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]

    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")

    for label in LABEL_COLS:
        df[label] = pd.to_numeric(
            df[label],
            errors="coerce"
        ).fillna(0).astype(int)

        df[label] = df[label].clip(0, 1)

    df[TEXT_COL] = (
        df[SOURCE_TEXT_COL]
        .fillna("")
        .apply(extract_test_method_code)
        .apply(clean_code_text)
    )

    extraction_failed = (df[TEXT_COL].str.strip() == "").sum()
    print("Rows without extracted test method code:", extraction_failed)

    df["token_len"] = df[TEXT_COL].apply(
        lambda x: len(simple_code_tokenizer(x))
    )

    df = df[
        (df["token_len"] >= MIN_TOKEN_LEN) &
        (df["token_len"] <= MAX_RAW_TOKEN_LEN)
    ].copy()

    df = df.drop_duplicates(
        subset=[REPO_COL, TEXT_COL] + LABEL_COLS
    ).copy()

    df["label_count"] = df[LABEL_COLS].sum(axis=1)
    df["label_combo"] = df[LABEL_COLS].astype(str).agg("_".join, axis=1)

    df = df.reset_index(drop=True)

    return df


def safe_train_val_split(trainval_df, val_size=0.15):
    trainval_df = trainval_df.copy()

    try:
        combo_counts = trainval_df["label_combo"].value_counts()
        can_stratify_combo = trainval_df["label_combo"].map(combo_counts).min() >= 2

        if can_stratify_combo:
            return train_test_split(
                trainval_df,
                test_size=val_size,
                random_state=SEED,
                shuffle=True,
                stratify=trainval_df["label_combo"]
            )

        label_count_counts = trainval_df["label_count"].value_counts()
        can_stratify_count = trainval_df["label_count"].map(label_count_counts).min() >= 2

        if can_stratify_count:
            return train_test_split(
                trainval_df,
                test_size=val_size,
                random_state=SEED,
                shuffle=True,
                stratify=trainval_df["label_count"]
            )

    except ValueError:
        pass

    return train_test_split(
        trainval_df,
        test_size=val_size,
        random_state=SEED,
        shuffle=True
    )


def print_data_report(df, name):
    print(f"\n===== {name} =====")
    print("Rows:", len(df))
    print("Avg token_len:", round(df["token_len"].mean(), 2))
    print("Median token_len:", round(df["token_len"].median(), 2))
    print("Label positive counts:")
    print(df[LABEL_COLS].sum())
    print("Label positive ratio:")
    print(df[LABEL_COLS].mean().round(4))


# =========================================================
# DATASET
# =========================================================

class TestSmellDataset(Dataset):
    def __init__(self, df, vocab, text_col, label_cols, max_len=512):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.text_col = text_col
        self.label_cols = label_cols
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        text = row[self.text_col]

        input_ids = encode_text(
            text,
            self.vocab,
            self.max_len
        )

        labels = row[self.label_cols].values.astype(np.float32)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.float)
        }


# =========================================================
# MODEL
# =========================================================

class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        num_labels,
        pad_idx=0,
        dropout=0.35
    ):
        super().__init__()

        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        lstm_out_dim = hidden_dim * 2

        self.attention = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_out_dim // 2),
            nn.Tanh(),
            nn.Linear(lstm_out_dim // 2, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim * 3, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels)
        )

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)

        outputs, _ = self.lstm(embedded)

        mask = (input_ids != self.pad_idx).unsqueeze(-1).float()

        masked_outputs = outputs * mask

        sum_outputs = masked_outputs.sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        mean_pool = sum_outputs / lengths

        outputs_for_max = outputs.masked_fill(mask == 0, -1e9)
        max_pool = outputs_for_max.max(dim=1).values

        attn_scores = self.attention(outputs)
        attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_weights = torch.softmax(attn_scores, dim=1)
        attn_pool = (outputs * attn_weights).sum(dim=1)

        combined = torch.cat(
            [mean_pool, max_pool, attn_pool],
            dim=1
        )

        logits = self.classifier(combined)

        return logits


# =========================================================
# WEIGHTS
# =========================================================

def compute_pos_weight(train_df, label_cols, max_pos_weight=3.0):
    y = train_df[label_cols].values.astype(np.float32)

    pos = y.sum(axis=0)
    neg = len(y) - pos

    pos_weight = neg / np.clip(pos, a_min=1, a_max=None)
    pos_weight = np.clip(pos_weight, 1.0, max_pos_weight)

    return torch.tensor(pos_weight, dtype=torch.float).to(DEVICE)


def compute_sample_weights(train_df, label_cols):
    y = train_df[label_cols].values.astype(np.float32)

    label_pos = y.sum(axis=0)
    label_freq = label_pos / max(len(train_df), 1)

    label_weights = 1.0 / np.clip(label_freq, 0.02, 1.0)
    label_weights = np.clip(label_weights, 1.0, 8.0)

    sample_weights = np.ones(len(train_df), dtype=np.float32)

    for i in range(len(train_df)):
        active = y[i] == 1

        if active.any():
            sample_weights[i] = label_weights[active].mean()
        else:
            sample_weights[i] = 0.75

    sample_weights = np.clip(sample_weights, 0.5, 8.0)

    return sample_weights


# =========================================================
# TRAIN / PREDICT / EVALUATE
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(input_ids)
        loss = criterion(logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def predict_probs(model, loader):
    model.eval()

    all_probs = []
    all_true = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            labels = batch["labels"].cpu().numpy()

            logits = model(input_ids)
            probs = torch.sigmoid(logits).cpu().numpy()

            all_probs.append(probs)
            all_true.append(labels)

    y_prob = np.vstack(all_probs)
    y_true = np.vstack(all_true)

    return y_true, y_prob


def calculate_metrics(y_true, y_pred, label_cols):
    result = {}

    result["micro_f1"] = f1_score(
        y_true,
        y_pred,
        average="micro",
        zero_division=0
    )

    result["macro_f1"] = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    result["hamming_loss"] = hamming_loss(y_true, y_pred)

    result["exact_match"] = accuracy_score(y_true, y_pred)

    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        average=None,
        zero_division=0
    )

    for i, label in enumerate(label_cols):
        result[f"{label}_precision"] = p[i]
        result[f"{label}_recall"] = r[i]
        result[f"{label}_f1"] = f1[i]
        result[f"{label}_support"] = support[i]

    return result


def tune_global_threshold_micro(y_true, y_prob):
    candidate_thresholds = np.arange(0.05, 0.91, 0.01)

    best_t = 0.5
    best_micro = -1.0

    for t in candidate_thresholds:
        y_pred = (y_prob >= t).astype(int)

        micro = f1_score(
            y_true,
            y_pred,
            average="micro",
            zero_division=0
        )

        if micro > best_micro:
            best_micro = micro
            best_t = t

    return float(best_t), float(best_micro)


def evaluate_by_threshold(y_true, y_prob, threshold, label_cols):
    y_pred = (y_prob >= threshold).astype(int)

    result = calculate_metrics(
        y_true,
        y_pred,
        label_cols
    )

    return result, y_pred


# =========================================================
# MAIN
# =========================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_path",
        type=str,
        default=r"dataset_train_with_34_features_from_joint.csv"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"results_bilstm_testcode_only_improved"
    )

    args = parser.parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, encoding="utf-8-sig")

    print("Loaded:", data_path)
    print("Original rows:", len(df))

    df = preprocess_dataframe(df)

    print_data_report(df, "FULL DATA AFTER PREPROCESS")

    repos = sorted(df[REPO_COL].unique())

    all_results = []
    all_predictions = []

    print("Total repos:", len(repos))

    for fold_idx, test_repo in enumerate(repos, start=1):
        print("\n" + "=" * 90)
        print(f"Fold {fold_idx}/{len(repos)} | Test repo: {test_repo}")
        print("=" * 90)

        trainval_df = df[df[REPO_COL] != test_repo].copy()
        test_df = df[df[REPO_COL] == test_repo].copy()

        if len(test_df) == 0 or len(trainval_df) == 0:
            print("Skipped empty fold.")
            continue

        train_df, val_df = safe_train_val_split(
            trainval_df,
            val_size=0.15
        )

        train_df = train_df.copy()
        val_df = val_df.copy()
        test_df = test_df.copy()

        print_data_report(train_df, "TRAIN")
        print_data_report(val_df, "VALIDATION")
        print_data_report(test_df, "TEST")

        vocab = build_vocab(
            train_df[TEXT_COL].fillna("").tolist(),
            max_vocab_size=MAX_VOCAB_SIZE,
            min_freq=MIN_FREQ
        )

        print("Vocab size:", len(vocab))

        train_dataset = TestSmellDataset(
            train_df,
            vocab,
            TEXT_COL,
            LABEL_COLS,
            max_len=MAX_LEN
        )

        val_dataset = TestSmellDataset(
            val_df,
            vocab,
            TEXT_COL,
            LABEL_COLS,
            max_len=MAX_LEN
        )

        test_dataset = TestSmellDataset(
            test_df,
            vocab,
            TEXT_COL,
            LABEL_COLS,
            max_len=MAX_LEN
        )

        if USE_SAMPLER:
            sample_weights = compute_sample_weights(
                train_df,
                LABEL_COLS
            )

            sampler = WeightedRandomSampler(
                weights=torch.tensor(sample_weights, dtype=torch.float),
                num_samples=len(sample_weights),
                replacement=True
            )

            train_loader = DataLoader(
                train_dataset,
                batch_size=BATCH_SIZE,
                sampler=sampler
            )
        else:
            train_loader = DataLoader(
                train_dataset,
                batch_size=BATCH_SIZE,
                shuffle=True
            )

        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        model = BiLSTMClassifier(
            vocab_size=len(vocab),
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_labels=len(LABEL_COLS),
            pad_idx=vocab["<PAD>"],
            dropout=DROPOUT
        ).to(DEVICE)

        if USE_POS_WEIGHT:
            pos_weight = compute_pos_weight(
                train_df,
                LABEL_COLS,
                max_pos_weight=MAX_POS_WEIGHT
            )

            criterion = nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )
        else:
            criterion = nn.BCEWithLogitsLoss()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY
        )

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2
        )

        best_val_micro_f1 = -1.0
        best_threshold = 0.5
        best_state_dict = None
        patience_counter = 0

        for epoch in range(1, EPOCHS + 1):
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion
            )

            y_val_true, y_val_prob = predict_probs(
                model,
                val_loader
            )

            threshold, val_micro = tune_global_threshold_micro(
                y_val_true,
                y_val_prob
            )

            val_result, _ = evaluate_by_threshold(
                y_val_true,
                y_val_prob,
                threshold,
                LABEL_COLS
            )

            scheduler.step(val_result["micro_f1"])

            print(
                f"Epoch {epoch:02d} | "
                f"loss={train_loss:.4f} | "
                f"val_micro_f1={val_result['micro_f1']:.4f} | "
                f"val_macro_f1={val_result['macro_f1']:.4f} | "
                f"threshold={threshold:.2f}"
            )

            if val_result["micro_f1"] > best_val_micro_f1:
                best_val_micro_f1 = val_result["micro_f1"]
                best_threshold = threshold

                best_state_dict = {
                    k: v.cpu().clone()
                    for k, v in model.state_dict().items()
                }

                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                print("Early stopping.")
                break

        if best_state_dict is not None:
            model.load_state_dict(
                {
                    k: v.to(DEVICE)
                    for k, v in best_state_dict.items()
                }
            )

        y_test_true, y_test_prob = predict_probs(
            model,
            test_loader
        )

        test_result, y_test_pred = evaluate_by_threshold(
            y_test_true,
            y_test_prob,
            best_threshold,
            LABEL_COLS
        )

        test_result["test_repo"] = test_repo
        test_result["train_size"] = len(train_df)
        test_result["val_size"] = len(val_df)
        test_result["test_size"] = len(test_df)
        test_result["vocab_size"] = len(vocab)
        test_result["best_val_micro_f1"] = best_val_micro_f1
        test_result["best_threshold"] = best_threshold
        test_result["model"] = "BiLSTM / Test Method Code Only - Improved Preprocessing"

        all_results.append(test_result)

        print("\nTest result:")
        print({
            "micro_f1": test_result["micro_f1"],
            "macro_f1": test_result["macro_f1"],
            "hamming_loss": test_result["hamming_loss"],
            "exact_match": test_result["exact_match"],
            "best_threshold": best_threshold
        })

        pred_cols = [REPO_COL]

        if "testCase_norm" in test_df.columns:
            pred_cols.append("testCase_norm")
        elif "testCase" in test_df.columns:
            pred_cols.append("testCase")

        pred_df = test_df[pred_cols].copy()

        for i, label in enumerate(LABEL_COLS):
            pred_df[f"{label}_true"] = y_test_true[:, i].astype(int)
            pred_df[f"{label}_pred"] = y_test_pred[:, i].astype(int)
            pred_df[f"{label}_prob"] = y_test_prob[:, i]

        pred_df["threshold"] = best_threshold
        pred_df["test_repo"] = test_repo

        all_predictions.append(pred_df)

        temp_results_df = pd.DataFrame(all_results)

        temp_results_df.to_csv(
            output_dir / "lopo_bilstm_testcode_only_results_partial.csv",
            index=False,
            encoding="utf-8-sig"
        )

        safe_repo_name = str(test_repo).replace("/", "_").replace("\\", "_").replace(":", "_")

        vocab_path = output_dir / f"vocab_bilstm_testcode_only_{safe_repo_name}.json"

        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(
                vocab,
                f,
                ensure_ascii=False,
                indent=2
            )

    results_df = pd.DataFrame(all_results)

    if len(all_predictions) > 0:
        predictions_df = pd.concat(
            all_predictions,
            ignore_index=True
        )
    else:
        predictions_df = pd.DataFrame()

    results_path = output_dir / "lopo_bilstm_testcode_only_results.csv"
    pred_path = output_dir / "lopo_bilstm_testcode_only_predictions.csv"

    results_df.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig"
    )

    predictions_df.to_csv(
        pred_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 90)
    print("FINAL LOPO RESULTS: BiLSTM / Test Method Code Only")
    print("=" * 90)

    print(results_df)

    metric_cols = [
        "micro_f1",
        "macro_f1",
        "hamming_loss",
        "exact_match"
    ]

    if len(results_df) > 0:
        print("\nUnweighted Average:")
        print(results_df[metric_cols].mean())

        print("\nWeighted Average by test_size:")
        weights = results_df["test_size"]

        for col in metric_cols:
            value = (results_df[col] * weights).sum() / weights.sum()
            print(f"{col}: {value:.6f}")

        print("\nSTD:")
        print(results_df[metric_cols].std())

        print("\nTotal folds:", len(results_df))
        print("Total test samples:", int(weights.sum()))

    print("\nSaved:")
    print(results_path)
    print(pred_path)


if __name__ == "__main__":
    main()
