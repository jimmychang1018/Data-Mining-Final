# 論文 Table 1 與逐點評估

`paper_table1.csv` 收錄論文 §4.2 的 Table 1（PDF 第 9 頁，印刷頁碼 61）。SWaT 與 WADI 各有 9 種方法，基準方法的數值沿用論文引用的結果。

| 欄位 | 單位／意義 |
|---|---|
| `dataset` | SWaT 或 WADI |
| `method` | PCA、KNN、FB、AE、DAGMM、LSTM-VAE、MAD-GAN、GDN、TOPOMA |
| `precision_percent`, `recall_percent` | 原表百分比，0–100 |
| `f1` | 原表 0–1 數值，保留原印兩位小數 |
| `parameterized`, `training`, `online` | 原表 Feature 欄 |
| `pdf_page`, `printed_page`, `table` | 來源頁與表號 |

論文中 TOPOMA 的 Precision、Recall、F1 在 SWaT 上分別為 24.57%、73.36%、0.37，在 WADI 上為 19.66%、46.53%、0.28。

## 計算方式

`src/step4/evaluation.py` 從偵測 NPZ 的 `labels` 和 `predictions` 重算指標。兩者都須為非空、等長的一維 0/1 陣列。若檔案同時包含 `scores` 與 `thresholds`，程式也核對 `predictions == (scores > thresholds)`。缺少標籤時，評估會中止。

```text
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 Precision Recall / (Precision + Recall)
```

評估涵蓋全部時間點，包括啟動期，並保留各點的原始預測。指標分母為零時記為 0，同時列出混淆矩陣與實際異常數。測試標籤僅用於評分。

`comparison.csv` 將論文的百分比除以 100，讓 `paper_*` 與 `implementation_*` 使用相同尺度。`delta_*` 是實作值減去論文值，乘以 100 即為百分點差 `delta_*_pp`。

`experiment.csv` 記錄指標、TP/FP/FN/TN、樣本數、來源 NPZ 路徑和 SHA-256。若偵測檔有同名 JSON，`report.json` 也收錄該次執行的設定快照。根目錄的 `config.json` 用於新執行的偵測。

## 比對偵測結果

在專案根目錄的虛擬環境中執行，將 `--result` 改為要比對的偵測檔。

```bash
python -m src.analysis.compare_results \
  --dataset SWaT --result result/時間戳記_detect/detection.npz \
  --output-root result \
  --data-note '請記錄資料來源、版本與降採樣設定'
```

重新偵測可使用 `bash script/run_topoma.sh`，模型設定取自 `config.json`。每次比較建立 `result/YYYYMMDD_HHMMSS_compare/`（台北時間），存放四種報告、`paper_table1.csv` 快照、`run.json` 和 `logs/compare.log`。`src/utils/logger.py` 依 `--config` 指定的 logging 設定寫入日誌。`--output-root` 指定輸出父目錄，`--output-dir` 為其別名。

自 2026-11-11 起，SWaT 預設由官方 Excel 讀取原始資料，每 10 筆聚合一次。早期 SensitiveHUE 資料及 WADI 實驗收錄於 [差異分析](difference_analysis.md)。論文使用的正常資料版本、標籤平票與尾端處理仍待確認，因此比較報告標示為 `reference_only`。

流程與各步驟的輸入、輸出見[評估流程圖](comparison_flowchart.mmd)。
