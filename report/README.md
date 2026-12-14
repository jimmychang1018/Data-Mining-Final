# TOPOMA reproduction results

Results from 25 November 2026. For SWaT and WADI, one test window covers ten readings. Each sensor value is the window median and the window label is the majority label. Installation, data files and commands are in the [project README](../README.md).

## Figure 3. Synthetic data

We reconstructed the signals from the published figure. With seed 0, an alarm fell inside five of the eight attack intervals (#1, #2, #3, #6 and #7). For #4, the first associated alarm came after the interval ended.

We compared local projection matrices for events #1, #2, #3 and #6. The sensor with the largest diagonal change matched the paper for #1 and #3. The CSV files report both detection by interval and metrics by time step.

[Signals and scores](figure3/fig3ab.png), [local heatmaps](figure3/heatmap_window.png), [sensor comparison](figure3/sensor_matches.csv), [detection by event](figure3/events.csv), [overall detection metrics](figure3/overall_metrics.csv).

## Figure 4. WADI sensor ranking

After excluding `2B_AIT_002_PV`, the highest score across the 126-channel series was 77.182 at processed index 15,000. At that point, `2_FIT_001_PV` had the largest diagonal change in the local projection matrix. Using the moving-average matrix gave a different sensor, `2_MCV_007_CO`.

[Signals](figure4/figure4_a.png), [scores](figure4/figure4_b.png), [local matrix](figure4/figure4_c_local.png), [EMA matrix at the paper scale](figure4/figure4_c_ema_paper_scale.png), [local traces](figure4/figure4_d_local.png), [EMA traces](figure4/figure4_d_ema.png), [ranking](figure4/sensor_ranking.csv), [settings and peak](figure4/summary.json).

## SWaT normal data and update weights

Both runs use the same test readings, timestamps and labels. The v1 normal data omit the first 1,800 readings of v0, so the two runs use different means and standard deviations for standardization. With full threshold updates, F1 was 0.3706 for v0 and 0.4383 for v1.

For the first 1,000 windows, every score contributes its full weight to the threshold statistics. After that, the chosen weight applies to windows flagged as anomalous. On v0, weight 0.2 gave 23.27% precision and 78.05% recall. Table 1 of the paper gives 24.57% and 73.36%. We added the half-weight setting after inspecting an earlier run on the same test stream.

In a separate compression test, the three-standard-deviation setting raised F1 by 0.000356 on v0 and 0.000398 on v1.

[Weight sweep and false positive rates](swat-weights/weights.csv), [baseline and paper](swat-weights/paper_comparison.csv), [compression](swat-weights/compression.csv), [weight curves](swat-weights/anomaly_weight.png), [precision–recall plot](swat-weights/precision_recall_tradeoff.png).

## SWaT start-up alarms

We marked the first 5,000 windows as normal after running the detector, then scored all 44,991 windows. False positives fell from 1,665 to 769, false negatives rose from 3,838 to 4,279, and F1 fell from 0.371 to 0.318.

[Warm-up table](swat-warmup/warmup.csv), [warm-up plot](swat-warmup/warmup.png), [start-up scores](swat-warmup/startup_diagnosis.png), [full timeline](swat-warmup/timeline.png).

## WADI compression

This run includes all 127 channels. Of the 17,280 test windows, 995 were anomalous. The baseline detected 442 of 665 anomalous windows in the first 24 hours and 0 of 330 in the last 24 hours.

With logarithmic compression starting three standard deviations above the normal upper bound, the detector caught 90 of the 330 anomalous windows in the last 24 hours. Over the full test, recall rose from 44.42% to 55.28% and F1 from 0.1970 to 0.2411. We compared compression settings and measured the gain on the same labeled stream.

[Baseline by period](wadi/baseline_periods.csv), [compression](wadi/compression.csv), [update weights](wadi/weight.csv), [start-up alarms](wadi/warmup.csv).

## Run environment

The experiments ran on an Apple Silicon CPU with Python 3.11.11, NumPy 2.4.6, pandas 3.1.1, Matplotlib 3.11.2, scikit-learn 1.9.1 and openpyxl 3.1.5. The SWaT weight experiment used the implementation from commit `f0836eb` on top of integration revision `09e2316`.
