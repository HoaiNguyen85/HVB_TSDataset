# =========================================================
# BiLSTM Test-Code + Production-Code + Production Metrics / No Attention
# LOPO Evaluation for Multi-label Test Smell Detection
# =========================================================

import re
import json
import random
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score,
    hamming_loss,
    accuracy_score,
    precision_recall_fscore_support
)

# =========================================================
# CONFIG
# =========================================================

DATA_PATH = Path(
    "dataset_train_with_34_features_from_joint.csv"
)

OUTPUT_DIR = Path(
    "results_bilstm_test_prod_code_metrics_34_features_no_attention"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLS = [
    "EagerTest",
    "MysteryGuest",
    "ResourceOptimism",
    "TestRedundancy"
]

TEXT_COL = "joint_test_prod_code"
TEST_TEXT_COL = "test_code_part"
PROD_TEXT_COL = "prod_code_part"



SMELL_FEATURE_COLS = [
    "resource_open_count",
    "resource_close_count",
    "resource_unclosed_delta",
    "resource_close_ratio",
    "has_try_with_resource",

    "assert_position_std",
    "assert_position_range",
    "assert_gap_mean",
    "assert_gap_max",
    "assert_in_first_third",
    "assert_in_middle_third",
    "assert_in_last_third",
    "num_distinct_assert_types",

    "num_assert_clusters",
    "act_assert_interleave_count",

    "num_distinct_declared_types",
    "num_local_var_declarations",
    "num_unique_method_calls",
    "total_method_calls",

    "num_code_sections",
    "blank_line_ratio",
    "max_indent_depth",
    "mean_indent_depth",

    "num_string_literals",
    "str_has_filepath_chars",
    "str_has_url",
    "str_has_sql",
    "str_max_length",

    "method_name_word_count",
    "method_name_is_setup",
    "method_name_has_and_or",

    "has_throws_in_signature",
    "num_catch_blocks",
    "catch_without_assert"
]

PROD_METRIC_COLS = [
    "prod_cbo",
    "prod_rfc",
    "prod_wmc",
    "prod_loc"
]

NUMERIC_FEATURE_COLS = PROD_METRIC_COLS + SMELL_FEATURE_COLS

MAX_LEN_TEST = 512
MAX_LEN_PROD = 512
MAX_VOCAB_SIZE = 50000
MIN_FREQ = 2

BATCH_SIZE = 32
EMBED_DIM = 128
HIDDEN_DIM = 128
ENCODER_OUT_DIM = 128
PROD_METRIC_HIDDEN_DIM = 64

NUM_LAYERS = 1
DROPOUT = 0.35
EPOCHS = 20
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 4

USE_POS_WEIGHT = True
MAX_POS_WEIGHT = 3.0

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", DEVICE)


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
# TOKENIZER
# =========================================================

def simple_code_tokenizer(text):
    if pd.isna(text):
        return []

    text = str(text)

    tokens = re.findall(
        r"<STR>|<NUM>|<CHAR>|"
        r"[A-Za-z_][A-Za-z_0-9]*|"
        r"==|!=|<=|>=|&&|\|\||"
        r"[{}()\[\].,;:+\-*/%=<>]",
        text
    )

    return tokens


def build_vocab(texts, max_vocab_size=50000, min_freq=2):
    counter = Counter()

    for text in texts:
        tokens = simple_code_tokenizer(text)
        counter.update(tokens)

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

    ids = []
    for token in tokens[:max_len]:
        ids.append(vocab.get(token, vocab["<UNK>"]))

    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))

    return ids


# =========================================================
# SPLIT TEST AND PRODUCTION CODE FROM JOINT CODE
# =========================================================

def split_joint_test_prod_code(text):
    if pd.isna(text):
        return "", ""

    text = str(text)

    marker_pairs = [
        ("[TEST_METHOD_CODE]", "[PRODUCTION_CONTEXT]"),
        ("[TEST_CODE]", "[PRODUCTION_CODE]")
    ]

    for test_marker, prod_marker in marker_pairs:
        if test_marker in text and prod_marker in text:
            after_test = text.split(test_marker, 1)[1]
            test_part, prod_part = after_test.split(prod_marker, 1)
            return test_part.strip(), prod_part.strip()

    return text.strip(), ""


# =========================================================
# DATASET
# =========================================================

class TestProdCodeMetricDataset(Dataset):
    def __init__(
        self,
        df,
        vocab,
        test_text_col,
        prod_text_col,
        label_cols,
        prod_metric_cols,
        max_len_test=512,
        max_len_prod=512
    ):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab
        self.test_text_col = test_text_col
        self.prod_text_col = prod_text_col
        self.label_cols = label_cols
        self.prod_metric_cols = prod_metric_cols
        self.max_len_test = max_len_test
        self.max_len_prod = max_len_prod

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        test_text = row[self.test_text_col]
        prod_text = row[self.prod_text_col]

        test_ids = encode_text(
            test_text,
            self.vocab,
            self.max_len_test
        )

        prod_ids = encode_text(
            prod_text,
            self.vocab,
            self.max_len_prod
        )

        prod_metrics = row[self.prod_metric_cols].values.astype(np.float32)
        labels = row[self.label_cols].values.astype(np.float32)

        return {
            "test_ids": torch.tensor(test_ids, dtype=torch.long),
            "prod_ids": torch.tensor(prod_ids, dtype=torch.long),
            "prod_metrics": torch.tensor(prod_metrics, dtype=torch.float),
            "labels": torch.tensor(labels, dtype=torch.float)
        }


# =========================================================
# MODEL
# =========================================================

class CodeBiLSTMEncoder(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        out_dim,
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

        self.proj = nn.Sequential(
            nn.Linear(lstm_out_dim * 2, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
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

        combined = torch.cat(
            [mean_pool, max_pool],
            dim=1
        )

        vec = self.proj(combined)

        return vec


class BiLSTMTestProdCodeMetricFusion(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim,
        hidden_dim,
        encoder_out_dim,
        prod_metric_dim,
        prod_metric_hidden_dim,
        num_labels,
        pad_idx=0,
        dropout=0.35
    ):
        super().__init__()

        self.test_encoder = CodeBiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            out_dim=encoder_out_dim,
            pad_idx=pad_idx,
            dropout=dropout
        )

        self.prod_encoder = CodeBiLSTMEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            out_dim=encoder_out_dim,
            pad_idx=pad_idx,
            dropout=dropout
        )

        self.prod_metric_mlp = nn.Sequential(
            nn.Linear(prod_metric_dim, prod_metric_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prod_metric_hidden_dim, prod_metric_hidden_dim),
            nn.ReLU()
        )

        fusion_dim = encoder_out_dim * 2 + prod_metric_hidden_dim

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_labels)
        )

    def forward(self, test_ids, prod_ids, prod_metrics):
        test_vec = self.test_encoder(test_ids)
        prod_vec = self.prod_encoder(prod_ids)
        prod_metric_vec = self.prod_metric_mlp(prod_metrics)

        fused_vec = torch.cat(
            [test_vec, prod_vec, prod_metric_vec],
            dim=1
        )

        logits = self.classifier(fused_vec)

        return logits


# =========================================================
# LOSS WEIGHT
# =========================================================

def compute_pos_weight(train_df, label_cols, max_pos_weight=3.0):
    y = train_df[label_cols].values.astype(np.float32)

    pos = y.sum(axis=0)
    neg = len(y) - pos

    pos_weight = neg / np.clip(pos, a_min=1, a_max=None)
    pos_weight = np.clip(pos_weight, 1.0, max_pos_weight)

    return torch.tensor(pos_weight, dtype=torch.float).to(DEVICE)


# =========================================================
# TRAIN / PREDICT / EVALUATE
# =========================================================

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0

    for batch in loader:
        test_ids = batch["test_ids"].to(DEVICE)
        prod_ids = batch["prod_ids"].to(DEVICE)
        prod_metrics = batch["prod_metrics"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(test_ids, prod_ids, prod_metrics)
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
            test_ids = batch["test_ids"].to(DEVICE)
            prod_ids = batch["prod_ids"].to(DEVICE)
            prod_metrics = batch["prod_metrics"].to(DEVICE)
            labels = batch["labels"].cpu().numpy()

            logits = model(test_ids, prod_ids, prod_metrics)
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


def evaluate_by_global_threshold(y_true, y_prob, threshold, label_cols):
    y_pred = (y_prob >= threshold).astype(int)

    result = calculate_metrics(
        y_true,
        y_pred,
        label_cols
    )

    return result, y_pred


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

print("Loaded:", DATA_PATH)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())

if TEXT_COL not in df.columns:
    raise ValueError(f"Missing text column: {TEXT_COL}")

if "repo_key" not in df.columns:
    raise ValueError("Missing column: repo_key")

missing_labels = [col for col in LABEL_COLS if col not in df.columns]
if missing_labels:
    raise ValueError(f"Missing label columns: {missing_labels}")

missing_prod_cols = [col for col in NUMERIC_FEATURE_COLS if col not in df.columns]
if missing_prod_cols:
    raise ValueError(f"Missing production metric columns: {missing_prod_cols}")

df[TEXT_COL] = df[TEXT_COL].fillna("")

df[[TEST_TEXT_COL, PROD_TEXT_COL]] = df[TEXT_COL].apply(
    lambda value: pd.Series(split_joint_test_prod_code(value))
)

for label in LABEL_COLS:
    df[label] = pd.to_numeric(
        df[label],
        errors="coerce"
    ).fillna(0).astype(int)

for col in NUMERIC_FEATURE_COLS:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

    df[col] = df[col].replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)


# =========================================================
# LOPO
# =========================================================

repos = sorted(df["repo_key"].unique())

all_results = []
all_predictions = []

print("Total repos:", len(repos))


for fold_idx, test_repo in enumerate(repos, start=1):
    print("\n" + "=" * 90)
    print(f"Fold {fold_idx}/{len(repos)} | Test repo: {test_repo}")
    print("=" * 90)

    trainval_df = df[df["repo_key"] != test_repo].copy()
    test_df = df[df["repo_key"] == test_repo].copy()

    if len(test_df) == 0 or len(trainval_df) == 0:
        print("Skipped because train/test is empty.")
        continue

    train_df, val_df = train_test_split(
        trainval_df,
        test_size=0.15,
        random_state=SEED,
        shuffle=True
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    # Build one shared vocabulary using only training-fold code.
    vocab_texts = (
        train_df[TEST_TEXT_COL].fillna("").tolist()
        + train_df[PROD_TEXT_COL].fillna("").tolist()
    )

    vocab = build_vocab(
        vocab_texts,
        max_vocab_size=MAX_VOCAB_SIZE,
        min_freq=MIN_FREQ
    )

    print("Train size:", len(train_df))
    print("Val size:", len(val_df))
    print("Test size:", len(test_df))
    print("Vocab size:", len(vocab))

    # Scale production metrics
    scaler = StandardScaler()

    train_df[NUMERIC_FEATURE_COLS] = scaler.fit_transform(
        train_df[NUMERIC_FEATURE_COLS].values
    )

    val_df[NUMERIC_FEATURE_COLS] = scaler.transform(
        val_df[NUMERIC_FEATURE_COLS].values
    )

    test_df[NUMERIC_FEATURE_COLS] = scaler.transform(
        test_df[NUMERIC_FEATURE_COLS].values
    )

    train_dataset = TestProdCodeMetricDataset(
        df=train_df,
        vocab=vocab,
        test_text_col=TEST_TEXT_COL,
        prod_text_col=PROD_TEXT_COL,
        label_cols=LABEL_COLS,
        prod_metric_cols=NUMERIC_FEATURE_COLS,
        max_len_test=MAX_LEN_TEST,
        max_len_prod=MAX_LEN_PROD
    )

    val_dataset = TestProdCodeMetricDataset(
        df=val_df,
        vocab=vocab,
        test_text_col=TEST_TEXT_COL,
        prod_text_col=PROD_TEXT_COL,
        label_cols=LABEL_COLS,
        prod_metric_cols=NUMERIC_FEATURE_COLS,
        max_len_test=MAX_LEN_TEST,
        max_len_prod=MAX_LEN_PROD
    )

    test_dataset = TestProdCodeMetricDataset(
        df=test_df,
        vocab=vocab,
        test_text_col=TEST_TEXT_COL,
        prod_text_col=PROD_TEXT_COL,
        label_cols=LABEL_COLS,
        prod_metric_cols=NUMERIC_FEATURE_COLS,
        max_len_test=MAX_LEN_TEST,
        max_len_prod=MAX_LEN_PROD
    )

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

    model = BiLSTMTestProdCodeMetricFusion(
        vocab_size=len(vocab),
        embed_dim=EMBED_DIM,
        hidden_dim=HIDDEN_DIM,
        encoder_out_dim=ENCODER_OUT_DIM,
        prod_metric_dim=len(NUMERIC_FEATURE_COLS),
        prod_metric_hidden_dim=PROD_METRIC_HIDDEN_DIM,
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
    best_state_dict = None
    best_threshold = 0.5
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

        val_result, _ = evaluate_by_global_threshold(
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

    test_result, y_test_pred = evaluate_by_global_threshold(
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
    test_result["prod_metric_cols"] = ",".join(NUMERIC_FEATURE_COLS)
    test_result["model"] = "BiLSTM Test-Code + Production-Code + 34 Features / No Attention"

    all_results.append(test_result)

    print("\nTest result:")
    print({
        "micro_f1": test_result["micro_f1"],
        "macro_f1": test_result["macro_f1"],
        "hamming_loss": test_result["hamming_loss"],
        "exact_match": test_result["exact_match"],
        "best_threshold": best_threshold
    })

    pred_cols = ["repo_key"]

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

    # Save partial result after every fold
    temp_results_df = pd.DataFrame(all_results)

    temp_results_df.to_csv(
        OUTPUT_DIR / "lopo_bilstm_test_prod_code_34_features_no_attention_results_partial.csv",
        index=False,
        encoding="utf-8-sig"
    )

    safe_repo_name = str(test_repo).replace("/", "_").replace("\\", "_").replace(":", "_")

    vocab_path = OUTPUT_DIR / f"vocab_bilstm_test_prod_code_34_features_no_attention_{safe_repo_name}.json"

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(
            vocab,
            f,
            ensure_ascii=False,
            indent=2
        )


# =========================================================
# SAVE FINAL RESULTS
# =========================================================

results_df = pd.DataFrame(all_results)

if len(all_predictions) > 0:
    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )
else:
    predictions_df = pd.DataFrame()

results_path = OUTPUT_DIR / "lopo_bilstm_test_prod_code_metrics_34_features_no_attention_results.csv"
pred_path = OUTPUT_DIR / "lopo_bilstm_test_prod_code_metrics_34_features_no_attention_predictions.csv"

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
print("FINAL LOPO RESULTS: BiLSTM Test-Code + Production-Code + Metrics + 34 Features / No Attention")
print("=" * 90)

print(results_df)

metric_cols = [
    "micro_f1",
    "macro_f1",
    "hamming_loss",
    "exact_match"
]

if len(results_df) > 0:
    print("\nAverage Results:")
    print(results_df[metric_cols].mean())

    print("\nSTD:")
    print(results_df[metric_cols].std())

print("\nSaved:")
print(results_path)
print(pred_path)
