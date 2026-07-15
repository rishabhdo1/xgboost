# XGBoost Performance Analysis on IDS Datasets

## Overview
This project evaluates the performance of XGBoost on multiple Network Intrusion Detection datasets:
- NSL-KDD
- UNSW-NB15
- CICIDS2017

It is designed for comparative research, not real-time detection.

## Project Structure

```text
XGBoost_Performance_Analysis/
|
|-- datasets/
|   |-- NSL_KDD/
|   |-- UNSW_NB15/
|   `-- CICIDS2017/
|-- models/
|-- results/
|-- graphs/
|-- reports/
|-- src/
|   |-- data_loader.py
|   |-- preprocessing.py
|   |-- trainer.py
|   |-- evaluator.py
|   |-- visualizer.py
|   |-- compare.py
|   |-- utils.py
|   `-- config.py
|-- main.py
|-- requirements.txt
`-- README.md
```

## Features
- Dataset loading with modular loader functions.
- Automatic dataset summary generation.
- Missing value handling, duplicate removal, categorical encoding.
- XGBoost training and model serialization.
- Full evaluation metrics and attack-wise metrics.
- Automatic graph generation as PNG.
- Cross-dataset comparison CSV and graphs.
- Research summary report generation.

## Dataset Placement
Place raw files inside these folders:
- datasets/NSL_KDD/
- datasets/UNSW_NB15/
- datasets/CICIDS2017/

The loader can combine multiple files per dataset directory.

## Installation

### Windows
```powershell
cd path\to\XGBoost_Performance_Analysis
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux (Ubuntu/Debian)
```bash
cd /path/to/XGBoost_Performance_Analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

### Windows
```powershell
cd path\to\XGBoost_Performance_Analysis
.\.venv\Scripts\Activate.ps1
python main.py
```

### Linux
```bash
cd /path/to/XGBoost_Performance_Analysis
source .venv/bin/activate
python main.py
```

## Prerequisites
- Python 3.9 or newer
- pip
- Internet access to install Python packages

If you are on Linux and `python` is not found, use `python3` instead.
If you are on Windows and PowerShell blocks script activation, run:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Key Outputs
### Results
- results/NSL_KDD_metrics.csv
- results/UNSW_metrics.csv
- results/CICIDS_metrics.csv
- results/overall_comparison.csv
- results/*_attack_metrics.csv

### Graphs
- graphs/confusion_matrix.png
- graphs/feature_importance.png
- graphs/f1_attack.png
- graphs/precision_attack.png
- graphs/recall_attack.png
- graphs/dataset_comparison.png
- graphs/training_time_comparison.png
- graphs/prediction_time_comparison.png
- graphs/overall_performance_comparison.png
- graphs/*_class_distribution.png
- graphs/*_confusion_matrix.png
- graphs/*_feature_importance.png

### Reports
- reports/*_summary.json
- reports/research_summary.md

## Notes
- No feature scaling is applied because XGBoost does not require it.
- Target column is inferred from common labels and can be configured in src/config.py.
- Add new datasets by implementing a loader in src/data_loader.py and updating configuration.
