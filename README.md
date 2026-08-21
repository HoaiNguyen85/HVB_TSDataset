# TSDataset: A Production-Aware Benchmark for Cross-Project Multi-label Test Smell Detection in Java projects

This repository provides the public artifacts for **TSDataset**, a production-aware benchmark for cross-project multi-label test smell detection in Java projects.

TSDataset explicitly links test cases with their corresponding production classes and enriches each instance with test-code information, production-code information, production-side structural metrics, 34 smell-aware numerical features, project identifiers, and multi-label test smell annotations.

## Test Smell Labels

TSDataset focuses on four representative test smells:

| Label | Full Name |
|---|---|
| ET | Eager Test |
| MG | Mystery Guest |
| RO | Resource Optimism |
| TR | Test Redundancy |

Each test case is represented as a multi-label instance, meaning that a single test case may contain more than one smell.

## Repository Structure

```text
TSDataset/
├── repos
├── README.md
├── dataset_processed_clean_masked_filtered.csv
├── dataset_train_method_level_compact_prod_from_original.csv
├── dataset_train_with_34_features_from_joint.csv
├── Scripts/
└── experiments/