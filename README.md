# TSDataset: A Production-Aware Benchmark for Cross-Project Multi-label Test Smell Detection in Java Projects

## Description

This repository contains the code, dataset artifacts, and experimental materials for **TSDataset**, a production-aware benchmark for cross-project multi-label test smell detection in Java projects.

TSDataset extends traditional test-code-only test smell datasets by explicitly linking each test case to its corresponding production class and enriching each instance with production-side information. Each retained instance contains test-code information, production-code information, production-side structural metrics, 34 smell-aware numerical features, project identifiers, and multi-label test smell annotations.

The benchmark is designed to support reproducible experiments under a **Leave-One-Project-Out (LOPO)** cross-project evaluation protocol.

## Repository URL

```text
https://github.com/HoaiNguyen85/TSDataset
```

## Dataset Information

TSDataset is constructed from Java open-source projects with manually labeled test smell annotations. The original dataset contains 9,633 manually labeled test cases. After repository validation, test-method extraction, test--production mapping, production-metric extraction, and filtering of incomplete or ambiguous instances, TSDataset retains:

```text
6,764 valid test cases from 58 Java open-source projects
```

Each test case is represented as a production-aware multi-label instance:

```text
(test code, production code, production metrics, smell-aware features, labels, project id)
```

The dataset focuses on four representative test smell labels:

| Label | Full Name |
|---|---|
| EagerTest | Eager Test |
| MysteryGuest | Mystery Guest |
| ResourceOptimism | Resource Optimism |
| TestRedundancy | Test Redundancy |

Each instance may contain zero, one, or multiple smell labels.

## Large Dataset File Notice

The full processed dataset file:

```text
dataset_processed_clean_masked_filtered.csv
```

is approximately **1.24 GB** and is therefore **not stored directly in this GitHub repository** because it exceeds the standard GitHub file-size limit for regular repository files.

The large processed dataset file should be made available through an external archival service such as:

- Zenodo,
- OSF,
- Kaggle Dataset,
- institutional repository,
- Google Drive, or
- Git Large File Storage (Git LFS), if sufficient storage quota is available.

Please replace the placeholder below with the final archival link:

```text
Full processed dataset: [TO BE ADDED: external download link]
```

This GitHub repository provides the README, source code, scripts, smaller processed artifacts, experimental outputs, and instructions required to reproduce the study. The full dataset file can be downloaded separately from the external link once available.

## Production Metrics

For each mapped production class, TSDataset includes four production-side structural metrics:

| Metric | Full Name | Description |
|---|---|---|
| CBO | Coupling Between Objects | Measures coupling between the production class and other classes |
| RFC | Response For a Class | Measures the response set of the production class |
| WMC | Weighted Methods per Class | Measures the aggregate method complexity of the production class |
| LOC | Lines of Code | Measures the size of the production class |

These metrics provide compact structural information about the production class under test and are used to evaluate whether production-side complexity, coupling, and size contribute to cross-project test smell detection.

## Smell-Aware Numerical Features

TSDataset also contains 34 smell-aware numerical features extracted from test methods. These features describe observable symptoms related to the investigated test smells.

The feature groups include:

1. resource lifecycle features,
2. assertion position and spread features,
3. assertion cluster structure features,
4. type and method diversity features,
5. code layout and structure features,
6. string-literal semantics features,
7. method-name signal features,
8. exception-handling features.

These features are intended to provide interpretable auxiliary signals for test smell detection.

## Code Information

The repository contains scripts and experimental code for:

- loading and preprocessing dataset files,
- extracting or preparing production-aware representations,
- training BiLSTM-based models,
- running Leave-One-Project-Out evaluation,
- tuning decision thresholds on validation data,
- computing multi-label evaluation metrics,
- saving fold-level predictions and results,
- supporting statistical analysis such as Wilcoxon signed-rank tests.

The main model families evaluated in the accompanying study include:

- traditional multi-label learning baselines,
- BiLSTM Test-Code Only,
- BiLSTM Joint Test--Production Code,
- BiLSTM Test--Production Code + Production Metrics,
- BiLSTM Test--Production Code + 34 Smell-Aware Features,
- BiLSTM Test--Production Code + Production Metrics + 34 Smell-Aware Features.

## Requirements

The experiments were implemented in Python. A typical environment includes:

```text
Python >= 3.10
PyTorch
scikit-learn
NumPy
pandas
SciPy
statsmodels
matplotlib
```

Install the main dependencies with:

```bash
pip install torch scikit-learn numpy pandas scipy statsmodels matplotlib
```

If CUDA is available, PyTorch can use GPU acceleration for training BiLSTM-based models.

## Usage Instructions

### 1. Clone the repository

```bash
git clone https://github.com/HoaiNguyen85/TSDataset.git
cd TSDataset
```

### 2. Download the large processed dataset

Download the large file from the external archival link:

```text
dataset_processed_clean_masked_filtered.csv
```

and place it in the repository root directory or in the dataset directory expected by the scripts.

If the script uses a smaller processed file, ensure that the corresponding CSV file is available in the expected path.

### 3. Install dependencies

```bash
pip install torch scikit-learn numpy pandas scipy statsmodels matplotlib
```

### 4. Run an experiment

Example command:

```bash
python Bi_LTSM_Test_Smell_test_prod_34_features.py
```

The script performs LOPO evaluation and saves fold-level results and predictions into the configured output directory.

### 5. Check outputs

Typical output files include:

```text
lopo_bilstm_*_results.csv
lopo_bilstm_*_predictions.csv
lopo_bilstm_*_results_partial.csv
```

These files can be used to compute test-size-weighted global metrics and paired statistical tests.

## Methodology

The dataset construction and evaluation workflow consists of the following steps:

1. collect Java open-source projects with JUnit test cases;
2. extract test classes and test methods;
3. attach manually labeled multi-label test smell annotations;
4. map test cases to corresponding production classes;
5. collect production-code information;
6. extract production metrics from the mapped production classes;
7. extract 34 smell-aware numerical features from test methods;
8. construct production-aware multi-label instances;
9. evaluate models using Leave-One-Project-Out validation.

For each LOPO fold, one project is held out as the test project. The remaining instances are used to form the training and validation partitions. Preprocessing components such as vocabulary construction, numerical feature scaling, threshold tuning, and model selection are fitted only on the training/validation side and never on the held-out test project.

The primary evaluation metrics are:

- Micro-F1,
- Macro-F1,
- Hamming Loss,
- Exact Match Ratio.

## Reproducibility Notes

To reproduce the results reported in the manuscript:

1. ensure that all dataset files are placed in the expected paths;
2. use the same random seed reported in the scripts;
3. run the LOPO evaluation scripts;
4. aggregate fold-level results using test-size-weighted averaging;
5. perform paired statistical analysis using fold-level metrics where applicable.

The full processed dataset file is stored externally due to file-size limitations, but the repository provides the code and instructions needed for reproducibility.

## Baseline Result Summary

The best detection-oriented model reported in the accompanying manuscript is:

```text
BiLSTM Test--Production Code + Production Metrics
```

with test-size-weighted LOPO results:

| Metric | Score |
|---|---:|
| Micro-F1 | 0.4202 |
| Macro-F1 | 0.2756 |
| Hamming Loss | 0.1650 |
| Exact Match | 0.5281 |

## Citation

If you use this dataset, code, or experimental materials, please cite the corresponding manuscript:

```bibtex
@article{hoai2026tsdataset,
  title={TSDataset: A Production-Aware Benchmark for Cross-Project Multi-label Test Smell Detection in Java Projects},
  author={Nguyen Thi Thuy Hoai and Nguyen Nang Hung Van and Nguyen Thanh Binh},
  year={2026}
}
```

The final citation information should be updated after publication.

## License

The processed dataset and code are provided for research and benchmarking purposes. The original Java open-source projects remain subject to their respective licenses.

If a formal license file is added to this repository, please follow the terms specified in that license.

## Contribution Guidelines

Contributions are welcome for:

- improving documentation,
- adding reproduction scripts,
- reporting issues in dataset loading or preprocessing,
- extending the benchmark to additional models,
- adding new statistical analysis scripts.

Please open an issue or submit a pull request through GitHub.

## Contact

For questions about the dataset or experiments, please contact:

```text
Nguyen Thi Thuy Hoai
FPT University, Danang, Vietnam
Email: hoaintt40@fe.edu.vn
```
