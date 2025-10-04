# Data Drift Detector

A command-line tool to detect data drift between two CSV files.

## Description

This script provides a simple way to detect data drift between a training dataset and a live dataset. It uses the two-sample Kolmogorov-Smirnov (KS) test to compare the distribution of numerical features common to both datasets. The tool will report whether drift is detected for each feature and give an overall assessment.

This is useful for monitoring machine learning models in production to decide when they need to be retrained.

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/Kevin-yyuan/drift_detector.git
   cd drift_detector
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

The script is run from the command line and accepts the following arguments:

- `--train_path`: (Required) Path to the baseline training data CSV.
- `--live_path`: (Required) Path to the live data CSV to check for drift.
- `--alpha`: (Optional) Significance level for the statistical test. Default is 0.05.

### Example

To run the drift detector with the sample data provided:

```bash
python3 drift_detector.py --train_path train.csv --live_path live.csv
```

This will produce a report similar to the following:

```
Comparing 'train.csv' and 'live.csv'
Significance Level (alpha): 0.05

Feature              | P-Value         | Drift Detected?
------------------------------------------------------------
feature1             | 0.341125        | NO
feature2             | 0.759370        | NO
feature3             | 0.400634        | NO
feature4             | 0.000000        | YES
------------------------------------------------------------
Overall Result: Data drift DETECTED. Model retraining may be necessary.
```
