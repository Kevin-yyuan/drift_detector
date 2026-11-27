# Data drift detector

**A command-line check that tells you when live data has moved away from what the model was trained on. On the sample files it flags the one shifted feature (p < 0.000001) and passes the three stable ones.**

[![License: MIT](https://img.shields.io/badge/license-MIT-teal.svg)](LICENSE) · [On kevinyy.com](https://www.kevinyy.com/#p-drift-detector)

## What it shows
- **The problem:** models degrade quietly when their inputs change, and nobody notices until the predictions are wrong.
- **The approach:** a two-sample Kolmogorov-Smirnov test per numeric column, with a significance level you choose.
- **The result:** in the sample, `feature4` moved from mean 0 to mean 5 and is flagged; `feature1` to `feature3` (p = 0.83, 0.08, 0.69) are not.

## Run it
```bash
uv venv && uv pip install -r requirements.txt
uv run python drift_detector.py --train_path train.csv --live_path live.csv --alpha 0.05
```

## How it works
For every numeric column in both files, `scipy.stats.ks_2samp` compares the two distributions. A p-value below `--alpha` marks the column as drifted, and any drift sets the overall result.

## Data
`create_test_data.py` writes 1,000 rows per file; `live.csv` shifts `feature4` on purpose.

## Limits and next steps
- **Many columns, many false alarms.** At alpha 0.05, about one column in twenty will look drifted by chance. A Bonferroni correction or a population stability index would be steadier.
- **Numeric columns only.** Categorical drift needs a chi-square test.
- **No seed** in `create_test_data.py`, so regenerated files give slightly different p-values.

MIT licensed. By [Kevin Y](https://www.kevinyy.com/).
