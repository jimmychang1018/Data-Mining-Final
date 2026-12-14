# PCA-SPE 基準與論文 Table 1 的比較

2026-10-13 的 PCA 實驗使用 SensitiveHUE 版 SWaT。2026-11-11 起程式預設讀取官方原始粒度的快取 `official_v0`。重跑舊表時要指定當時的資料版本。

## 異常分數

本專案的 PCA 基準位於 `src/PCS`，使用 [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) 擬合線性低維子空間，並以重建殘差的平方和（SPE）作為異常分數。

論文 Table 1 的基準數值引自 GDN，PCA 方法引用 Shyu et al. (2003)。§4.2 沒有列出主成分數、分數公式或門檻校準方式。以下是我們使用的 PCA-SPE 設定，參數在測試前固定。

## 資料切分與模型設定

實驗參數定義於 [configs/pca/config.json](../configs/pca/config.json)。

| 設定 | 本次值 | 說明 |
|---|---|---|
| n_components | 0.95 | 依正常擬合資料選取主成分，使累積解釋變異量達到 95% |
| calibration_fraction | 0.2 | 依時間順序取前 80% 擬合、後 20% 校準，未使用交叉驗證 |
| threshold_quantile | 0.99 | 正常校準分數第 99 百分位，線性插值 |
| svd_solver | full | 使用完整奇異值分解（SVD），保留各主成分的原始變異量 |
| batch_size | 8192 | 分批計算重建分數，不更改模型 |
| preprocessing.downsample | 10 | 校準與測試時，各感測器每 10 筆取中位數。擬合時保留輸入資料的時間粒度 |

正常資料依時間順序在 `floor(normal_rows * (1 - calibration_fraction))` 處切分。前段資料用於估計各欄的平均值、標準差及 PCA 主成分，校準集和測試集沿用相同的標準化參數。常數欄的除數設為 1。降採樣時，校準視窗位於切分點之後，標籤取眾數，平票記為 0，尾端不足一個視窗的觀測予以捨棄。

```text
z = (x - fit_mean) / fit_std
centered = z - pca_mean
reconstructed = centered @ components.T @ components + pca_mean
score = sum((z - reconstructed)^2)
threshold = quantile(normal_calibration_scores, 0.99)
prediction = 1 if score > threshold else 0
```

測試時沿用擬合好的 PCA 與校準門檻，逐點計算指標，未採用 point adjustment。

本次 SWaT 輸入已經過前處理，額外降採樣 10 倍與原始 10 秒聚合的對應關係尚待確認。WADI 沿用 CSV 鏡像的前處理結果。四個全缺值欄設為零，其餘先以前值填補，再以全部正常訓練資料的均值補齊起始缺值。此步驟早於 PCA 的 80/20 切分。僅標準化與主成分擬合使用時間序列前 80% 的資料。作者使用的資料版本、清理方式與 PCA 評估程序仍待確認。

## 實驗結果（2026-10-13）

下表的 Precision 與 Recall 以百分比表示，F1 採 0–1 尺度。原始比較數值見[論文 Table 1](paper_table1.csv)，本組結果見 [pca_results.csv](pca_results.csv)。

| 資料集／方法 | Precision % | Recall % | F1 |
|---|---:|---:|---:|
| SWaT 論文 PCA | 24.92 | 21.63 | 0.23 |
| SWaT 本次 PCA-SPE | 14.5603 | 94.2433 | 0.252237 |
| WADI 論文 PCA | 39.53 | 5.63 | 0.10 |
| WADI 本次 PCA-SPE | 6.2506 | 60.9045 | 0.113377 |

SWaT 使用 79,488 筆正常資料擬合模型，降採樣後有 1,987 個校準點和 8,998 個測試點。保留 13 個主成分，門檻為 7.00567103。混淆矩陣為 TP=1015、FP=5956、FN=62、TN=1965。

WADI 使用 967,680 筆正常資料擬合模型，降採樣後有 24,192 個校準點和 17,280 個測試點。保留 44 個主成分，門檻為 43.46651198。混淆矩陣為 TP=606、FP=9089、FN=389、TN=7196。

兩個資料集的 Precision 都低於論文，Recall 則高於論文。SWaT 和 WADI 的 F1 分別高出 0.022237 和 0.013377。雖然校準時只有約 1% 的正常點超過門檻，測試時的正常點卻分別有 75.19% 與 55.81% 被判為異常。作者的主成分、門檻及前處理設定不詳。

## 執行 PCA

`src/PCS/data.py` 處理切分與標準化，`src/PCS/detector.py` 負責 PCA 擬合、重建分數與門檻判斷。`src/PCS/config.py` 驗證設定，`src/PCS/run.py` 串接偵測與比較。共用入口 `src/main.py` 預設執行 TOPOMA，使用 PCA 時指定 `--method PCA`。實作測試在 `src/tests/test_pca.py`。[PCA 流程圖](pca_flowchart.mmd)

準備好資料並啟用虛擬環境後，在專案根目錄執行。

```bash
bash script/run_pca.sh --dataset SWaT
bash script/run_pca.sh --dataset WADI
```

`run_pca.sh` 每次建立一個 `_detect` 目錄和一個 `_compare` 目錄。`_detect` 保存 `detection.npz`、`detection.json`、`config.json`、`model.npz`、`calibration.npz`、`run.json` 及 `logs/detect.log`。`model.npz` 保存模型陣列，`detection.json` 記錄套件版本。

2026-10-13 的同名方法比較收錄在 [pca_results.csv](pca_results.csv)。CSV 的來源欄保留當時的本機執行路徑。

| 資料集 | 當時的偵測目錄 | 當時的比較目錄 |
|---|---|---|
| SWaT | `result/20261013_100507_detect/` | `result/20261013_100507_compare/` |
| WADI | `result/20261013_100506_detect/` | `result/20261013_100521_compare/` |

比較目錄保存 `experiment.csv`、`comparison.csv`、`report.md`、`report.json`、論文 CSV 快照、`run.json` 與 `compare.log`。`comparison.csv` 列出全部 9 個論文方法的差值。同名方法比較使用 `implementation_method=PCA` 且 `paper_method=PCA` 的資料列。歷史結果若缺少 `method` 欄位，程式會將其視為 TOPOMA，因此 PCA 偵測結果須同時保留 NPZ 和同名 JSON。
