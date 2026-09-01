# TSDataset: A Production-Aware Benchmark for Cross-Project Multi-label Test Smell Detection in Java Projects

**Version:** v1.0  
**Repository:** https://github.com/HoaiNguyen85/TSDataset

## Description

This repository provides the public artifacts for **TSDataset**, a production-aware benchmark for cross-project multi-label test smell detection in Java projects.

TSDataset extends traditional test-code-only test smell datasets by explicitly linking each test case to its corresponding production class. Each retained instance contains test-code information, production-code information, production-side structural metrics, 34 smell-aware numerical features, project identifiers, and multi-label test smell annotations.

The benchmark is designed to support reproducible experiments under a **Leave-One-Project-Out (LOPO)** cross-project evaluation protocol.

## Repository Structure

```text
TSDataset/
├── README.md
├── requirements.txt
├── entireDataset_crossproject.csv
├── dataset_train_method_level_compact_prod_from_original.csv
├── dataset_train_with_34_features_from_joint.csv
├── Scripts/
├── experiments/
└── repos/
    └── Java open-source repositories
```

### File and Folder Description

| Path | Description |
|---|---|
| `README.md` | Provides an overview of TSDataset, including dataset description, repository structure, usage instructions, requirements, methodology, citation information, and notes on large files. |
| `requirements.txt` | Lists the Python packages and versions required to run the preprocessing and experimental scripts. |
| `entireDataset_crossproject.csv` | Contains the original cross-project test smell dataset used as the starting point for constructing TSDataset. |
| `dataset_train_method_level_compact_prod_from_original.csv` | Contains a method-level processed dataset enriched with production-aware information extracted from the original dataset. |
| `dataset_train_with_34_features_from_joint.csv` | Contains the dataset with joint test--production code representation and 34 smell-aware numerical features. |
| `Scripts/` | Contains the source code used for dataset preprocessing, feature preparation, model training, LOPO evaluation, and statistical analysis. |
| `experiments/` | Contains experimental outputs, including fold-level results, prediction files, evaluation summaries, and statistical analysis results. |
| `repos/` | Contains or references the Java open-source repositories used to construct the dataset and extract test--production mappings. |

## Dataset Information

TSDataset is constructed from Java open-source projects with manually labeled test smell annotations. The original dataset contains **9,633 manually labeled test cases**. After repository validation, test-method extraction, test--production mapping, production-metric extraction, and filtering of incomplete or ambiguous instances, TSDataset retains:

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
| `EagerTest` | Eager Test |
| `MysteryGuest` | Mystery Guest |
| `ResourceOptimism` | Resource Optimism |
| `TestRedundancy` | Test Redundancy |

Each instance may contain zero, one, or multiple smell labels.

## Large Dataset File Notice

The full processed dataset file:

```text
dataset_processed_clean_masked_filtered.csv
```

is approximately **1.24 GB** and is therefore **not stored directly in this GitHub repository**, because it exceeds the standard GitHub file-size limit for regular repository files.
Link can download this file: https://drive.google.com/file/d/1WAH5Hs4TVa-b7QtejfNot97GkLmLvZeZ/view

## Production Metrics

For each mapped production class, TSDataset includes four production-side structural metrics:

| Metric | Full Name | Description |
|---|---|---|
| CBO | Coupling Between Objects | Measures coupling between the production class and other classes. |
| RFC | Response For a Class | Measures the response set of the production class. |
| WMC | Weighted Methods per Class | Measures the aggregate method complexity of the production class. |
| LOC | Lines of Code | Measures the size of the production class. |

These metrics provide compact structural information about the production class under test and are used to evaluate whether production-side complexity, coupling, response behavior, and size contribute to cross-project test smell detection.

## Smell-Aware Numerical Features

TSDataset also contains **34 smell-aware numerical features** extracted from test methods. These features describe observable symptoms related to the investigated test smells.

The feature groups include:

1. resource lifecycle features;
2. assertion position and spread features;
3. assertion cluster structure features;
4. type and method diversity features;
5. code layout and structure features;
6. string-literal semantics features;
7. method-name signal features;
8. exception-handling features.

These features are intended to provide interpretable auxiliary signals for test smell detection.

## Code Information

The repository contains scripts and experimental code for:

- loading and preprocessing dataset files;
- preparing production-aware representations;
- extracting or using production metrics and smell-aware features;
- training BiLSTM-based models;
- running Leave-One-Project-Out evaluation;
- tuning decision thresholds on validation data;
- computing multi-label evaluation metrics;
- saving fold-level predictions and results;
- supporting statistical analysis such as Wilcoxon signed-rank tests.

The main model families evaluated in the accompanying study include:

- traditional multi-label learning baselines;
- BiLSTM Test-Code Only;
- BiLSTM Joint Test--Production Code;
- BiLSTM Test--Production Code + Production Metrics;
- BiLSTM Test--Production Code + 34 Smell-Aware Features;
- BiLSTM Test--Production Code + Production Metrics + 34 Smell-Aware Features.

## Requirements

The experiments were implemented in Python. The main software environment used in this study is summarized below. Package versions should be kept consistent when reproducing the reported results.

| Component | Version | Purpose |
|---|---:|---|
| Operating system | Windows 10 64-bit | Experimental platform |
| Python | >= 3.10 | Runtime environment |
| PyTorch | 2.6.0+cu124 | Deep learning framework for BiLSTM-based models |
| torchvision | 0.21.0 | PyTorch ecosystem dependency |
| torchaudio | 2.6.0+cu124 | PyTorch ecosystem dependency |
| NumPy | 2.4.4 | Numerical computation |
| pandas | 3.0.3 | Dataset loading and preprocessing |
| SciPy | 1.17.1 | Scientific computing and statistical utilities |
| scikit-learn | 1.9.0 | Data splitting, scaling, and evaluation metrics |
| joblib | 1.5.3 | Parallel processing utilities used by scikit-learn |
| threadpoolctl | 3.6.0 | Thread control for numerical libraries |
| python-dateutil | 2.9.0.post0 | Date/time utility dependency |
| six | 1.17.0 | Compatibility dependency |
| NetworkX | 3.6.1 | Graph/network utility dependency |
| SymPy | 1.13.1 | Symbolic mathematics dependency |
| mpmath | 1.3.0 | Mathematical computation dependency |
| Pillow | 12.2.0 | Image processing dependency |
| Jinja2 | 3.1.6 | Template/runtime dependency |
| MarkupSafe | 3.0.3 | Jinja2 dependency |
| matplotlib | latest compatible version | Plotting and result visualization |
| statsmodels | latest compatible version | Statistical analysis support |

Install the dependencies with:

```bash
pip install -r requirements.txt
```

If CUDA is available, PyTorch can use GPU acceleration for training BiLSTM-based models.

## Computing Infrastructure

The experiments were conducted on a workstation with the following configuration:

| Component | Specification |
|---|---|
| Operating system | Windows 10 64-bit |
| CPU | AMD Ryzen 7 5700G with Radeon Graphics, 3.80 GHz |
| RAM | 16 GB |
| GPU | NVIDIA GeForce GTX 1650, 4 GB |
| Storage | Local SSD/HDD storage |
| GPU acceleration | CUDA-enabled PyTorch package where available |

## Usage Instructions

### 1. Clone the repository

```bash
git clone https://github.com/HoaiNguyen85/TSDataset.git
cd TSDataset
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Check dataset files

Ensure that the required CSV files are available in the repository root directory. The scripts may use one of the following files depending on the experiment:

```text
entireDataset_crossproject.csv
dataset_train_method_level_compact_prod_from_original.csv
dataset_train_with_34_features_from_joint.csv
dataset_processed_clean_masked_filtered.csv  # large file; not stored in GitHub
```

If a script requires the large processed file, obtain it separately from the corresponding author or from the external archival location once available.

### 4. Run an experiment

Example command:

```bash
python Scripts/Bi_LSTM_Test_Smell_test_prod_34_features.py
```

If the script is located in the repository root, run:

```bash
python Bi_LSTM_Test_Smell_test_prod_34_features.py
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

- Micro-F1;
- Macro-F1;
- Hamming Loss;
- Exact Match Ratio.

## Reproducibility Notes

To reproduce the results reported in the manuscript:

1. ensure that all required dataset files are placed in the expected paths;
2. install the dependencies listed in `requirements.txt`;
3. use the same random seed reported in the scripts;
4. run the LOPO evaluation scripts;
5. aggregate fold-level results using test-size-weighted averaging;
6. perform paired statistical analysis using fold-level metrics where applicable.

The full processed dataset file is stored externally or provided upon request due to file-size limitations, but the repository provides the code, smaller processed datasets, experimental outputs, and instructions needed for reproducibility.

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

- improving documentation;
- adding reproduction scripts;
- reporting issues in dataset loading or preprocessing;
- extending the benchmark to additional models;
- adding new statistical analysis scripts.

Please open an issue or submit a pull request through GitHub.

## Contact

For questions about the dataset or experiments, please contact:

```text
Nguyen Thi Thuy Hoai
FPT University, Danang, Vietnam
Email: hoaintt40@fe.edu.vn
```
