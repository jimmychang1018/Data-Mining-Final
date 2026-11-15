# 論文數據與比較規則

`paper_table1.csv` 人工轉錄自專案 PDF 的 Table 1：PDF 第 9 頁（從 1 起算）、印刷頁碼 61、§4.2。已對照該頁擷取文字逐列核對，包含 SWaT 與 WADI 各 9 種方法。這些 baseline 數字是 TOPOMA 論文引用的結果，並非本專案執行其他模型的結果。

| 欄位 | 單位／意義 |
|---|---|
| `dataset` | SWaT 或 WADI |
| `method` | PCA、KNN、FB、AE、DAGMM、LSTM-VAE、MAD-GAN、GDN、TOPOMA |
| `precision_percent`, `recall_percent` | 原表百分比，0–100 |
| `f1` | 原表 0–1 數值，保留原印兩位小數 |
| `parameterized`, `training`, `online` | 原表 Feature 欄 |
| `pdf_page`, `printed_page`, `table` | 來源頁與表號 |

保留原表 F1，不由 P/R 重算，也不自行修正原表的捨入差異。TOPOMA 的 SWaT 原載 `24.57, 73.36, 0.37`；WADI 原載 `19.66, 46.53, 0.28`。

## 計算方式

`src/step4/evaluation.py` 讀取偵測 NPZ 裡的 `labels` 和 `predictions`，要求兩者均為相同長度、非空的 0/1 一維陣列。若同时保存 `scores` 與 `thresholds`，會檢查 `predictions == (scores > thresholds)`。若沒有標籤會報錯，不會自行填零。指標從陣列重新計算，不採用既有 JSON 裡的 metrics。

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 Precision Recall / (Precision + Recall)
```

分母為零時按既有評估規則記為 0，並提供混淆矩陣及實際異常數，方便辨識無異常樣本的情況。使用逐點評估，不做 point adjustment、warm-up 排除或根據標籤調整門檻。

比較時先把論文 P/R 除以 100。`comparison.csv` 所有 `paper_*`、`implementation_*`、`delta_*` 均為 0–1 尺度；`delta_* = 實作 TOPOMA − 論文方法`，`delta_*_pp = delta_* × 100` 表示百分點，並非相對提升百分比。正負差異只有數值意義，不自動判定實驗是否成功重現。

`experiment.csv` 記錄實際指標、TP/FP/FN/TN、樣本數、來源 NPZ 路徑與 SHA-256。`report.json` 另保存同名執行 JSON 的設定快照（若有）；因此比較歷史結果時不會誤用目前的 `config.json`。目前 `config.json` 僅供新偵測執行載入。

## 執行入口

先自行啟用虛擬環境；腳本不包含 Conda 設定：

```bash
bash script/compare_results.sh \
  --dataset SWaT --result result/時間戳記_detect/detection.npz \
  --output-root result \
  --data-note '請記錄資料來源、版本與降採樣設定'
```

也可執行 `python src/analysis/compare_results.py`，參數相同。比較腳本不重跑模型；需重新偵測時，先修改 `config.json` 再執行 `bash script/run_topoma.sh`。每次比較建立 `result/YYYYMMDD_HHMMSS_compare/`（台北時間），內含四種報告、`paper_table1.csv` 快照、`run.json` 及 `logs/compare.log`。log 使用 `src/utils/logger.py`，由 `--config` 所指設定檔的 logging 區塊控制；模型指標仍以結果檔為準。`--output-root` 指定父資料夾，舊參數 `--output-dir` 是相同作用的別名。

2026-11-11 起 SWaT 預設由官方 Excel 直接準備原始粒度資料，再每 10 筆聚合；舊 SensitiveHUE 與 WADI 實驗見 `difference_analysis.md`，不可與新 SWaT 來源混用。比較報告仍標示 `reference_only`，因正常資料版本、平票／尾端等細節尚未全部確認與論文一致。

流程圖：[comparison_flowchart.mmd](comparison_flowchart.mmd)。所有 Python 程式與測試均放在 `src`，`script` 僅含 shell 入口。
