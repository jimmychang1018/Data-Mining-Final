# WADI 2017 experiments

From the repository root, run the four WADI comparisons with the settings used in the report.

```sh
python -m src.main reproduce wadi
```

| Output | Contents |
|---|---|
| [baseline_periods.csv](../../report/wadi/baseline_periods.csv) | Baseline confusion counts for the first 24 hours, the last 24 hours and the full test. |
| [weight.csv](../../report/wadi/weight.csv) | Detection metrics by anomaly update weight. Each weight applies from the first test window. |
| [compression.csv](../../report/wadi/compression.csv) | Detection metrics at each threshold for logarithmic compression. |
| [warmup.csv](../../report/wadi/warmup.csv) | False positives, false negatives and F1 after marking the first 0, 500, 1,000, 2,000 or 5,000 test windows as normal. Each evaluation includes the full test period. |

For installation and the names of the four source CSV files, see the [project README](../../README.md). The command converts the CSV files on first use. With an older cache that lacks checksums, it rebuilds the cache in the run directory if all four CSVs are available. With only the cache, it can check sensor order, array shapes and labels. Checking the original contents requires the hashes from conversion.

The reports describe the preprocessing and results in [Chinese](report-zh.html) and [English](report-en.html).

To run directly on prepared data, place `train.npy`, `test.npz` and `preprocessing.json` from the same conversion in `data/WADI/`. The test archive stores readings under `x` and labels under `y`. The manifest lists the 127 sensors in column order. Use a fresh output directory.

```sh
python -m src.experiments.wadi --data-dir data/WADI --output-dir result/wadi-experiments
```
