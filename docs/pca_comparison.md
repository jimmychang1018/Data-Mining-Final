# 自行實作 PCA 與論文 Table 1 PCA 比較

> 本文數字與 `pca_results.csv` 是 2026-10-13 的歷史結果，SWaT 使用 SensitiveHUE 已處理版本。2026-11-11 起 PCA 預設讀取官方 SWaT `official_v0` 原始粒度快取；新的完整 PCA 結果需另行執行，不能沿用下表。

## 方法與限制

依需求建立 `src/PCS`（資料夾名稱保留 PCS），使用 [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) 擬合線性低維子空間，異常分數採 **SPE 重建平方誤差**，而不是 TOPOMA 的移動平均算子。

TOPOMA PDF §4.2 說明 Table 1 的比較模型數字引用 GDN；PCA 欄引用 Shyu et al. (2003)。這篇 TOPOMA 論文沒有提供足以確認 PCA 主成分數、分數定義與門檻校準方式的細節。因此本次是「自己的 PCA 基準 vs 論文數字」，不是聲稱精確重現作者／Shyu 的 PCA classifier。參數在執行測試前固定，未搜尋測試集最佳 F1。

## 可重跑設定

[configs/pca/config.json](../configs/pca/config.json) 管理所有設定：

| 設定 | 本次值 | 說明 |
|---|---|---|
| n_components | 0.95 | 依正常 fit 資料，保留至少 95% 累積解釋變異量 |
| calibration_fraction | 0.2 | 正常資料時間後 20% 校準；前 80% 擬合；不打亂、不做 n-fold |
| threshold_quantile | 0.99 | 正常校準分數第 99 百分位，線性插值 |
| svd_solver | full | 決定性的完整 SVD，不 whitening |
| batch_size | 8192 | 分批計算重建分數，不更改模型 |
| preprocessing.downsample | 10 | calibration 與 test 每 10 筆取感測器中位數；fit 保留輸入粒度 |

切分位置為 `floor(normal_rows * (1 - calibration_fraction))`。標準化 mean/std 與 PCA 僅以正常資料前段估計；校準資料與 test 都套用這組 mean/std。常數欄除數為 1。校準視窗不跨越切分點。標籤取眾數、平票=0、丟棄不足一組尾端，沿用現有資料函式。

```text
z = (x - fit_mean) / fit_std
centered = z - pca_mean
reconstructed = centered @ components.T @ components + pca_mean
score = sum((z - reconstructed)^2)
threshold = quantile(normal_calibration_scores, 0.99)
prediction = 1 if score > threshold else 0
```

測試期間 PCA 與 threshold 不更新。測試標籤只用於計算最後指標，不用於選主成分數、估計門檻或 point adjustment。校準期約 1% 的超門檻比例不是測試資料的誤報率保證。

SWaT 是已處理版本，額外降採樣 10 倍不等於已確認的原始 10 秒資料。WADI 使用既有 CSV 鏡像的準備結果：四個全缺值欄位設零，其餘先 forward-fill、必要時以原本全部正常 train 的均值補值。此上游處理早於 PCA 的 80/20 切分，所以 PCA 的切分隔離的是縮放／主成分擬合與門檻校準，不宣稱原始缺值處理也是以 80% fit 子集重做。和論文的資料版本、清理、PCA 協定仍未確認一致。

## 本次實際結果（2026-10-13）

以下 P/R 為百分比，F1 為 0–1。原表是 [paper_table1.csv](paper_table1.csv)，本次對照彙整為 [pca_results.csv](pca_results.csv)。

| 資料集／方法 | Precision % | Recall % | F1 |
|---|---:|---:|---:|
| SWaT 論文 PCA | 24.92 | 21.63 | 0.23 |
| SWaT 本次 PCA-SPE | 14.5603 | 94.2433 | 0.252237 |
| WADI 論文 PCA | 39.53 | 5.63 | 0.10 |
| WADI 本次 PCA-SPE | 6.2506 | 60.9045 | 0.113377 |

SWaT：79,488 列正常 fit，1,987 個降採樣校準點，8,998 個測試點；13 個主成分，threshold=7.00567103。TP=1015、FP=5956、FN=62、TN=1965。

WADI：967,680 列正常 fit，24,192 個降採樣校準點，17,280 個測試點；44 個主成分，threshold=43.46651198。TP=606、FP=9089、FN=389、TN=7196。

F1 分別比原表高 0.022237／0.013377，但 P/R 組合相差很大。正常校準的超門檻率均約 1%，測試正常點的誤報率卻為 SWaT 75.19%、WADI 55.81%。不能解讀為同協定下穩定優於論文或已成功重現；也沒有為貼近論文而調整門檻。主成分與閾值政策不同、原始資料／前處理未確認一致，均限制可比性。

## 程式與產物

- `src/PCS/detector.py`：`PCAConfig`、PCA 擬合、分批重建分數、固定門檻判斷。
- `src/PCS/data.py`：正常資料時間切分、fit-only 標準化、校準／測試降採樣。
- `src/PCS/config.py`：嚴格驗證 JSON 參數。
- `src/PCS/run.py`：執行、保存結果，並呼叫既有 compare shell 腳本。
- `src/main.py --method PCA`：共用接口；預設 TOPOMA 行為保持不變。
- `src/tests/test_pca.py`：解析誤差、嚴格門檻、切分隔離、批次一致性、模型保存／重算與方法標記。
- [pca_flowchart.mmd](pca_flowchart.mmd)：step1–step4 框架、function 的輸入／輸出與 control flow。

執行時自行啟用虛擬環境，腳本不指定 Conda：

```bash
bash script/run_pca.sh --dataset SWaT
bash script/run_pca.sh --dataset WADI
```

資料需事先以既有腳本下載／準備。每次 `run_pca.sh` 自動產生 `_detect` 與 `_compare`，不覆寫舊資料。偵測目錄含 `detection.npz/json`、`config.json`、`model.npz`、`calibration.npz`、`run.json`、`logs/detect.log`；model.npz 只保存數值陣列，不用 pickle。版本資訊記錄在 detection.json。

本次產物：

- SWaT 偵測：[20261013_100507_detect](../result/20261013_100507_detect/detection.json)；比較：[20261013_100507_compare](../result/20261013_100507_compare/comparison.csv)。
- WADI 偵測：[20261013_100506_detect](../result/20261013_100506_detect/detection.json)；比較：[20261013_100521_compare](../result/20261013_100521_compare/comparison.csv)。

比較目錄均包含 `experiment.csv`、`comparison.csv`、`report.md/json`、論文 CSV 快照、run.json 與 compare.log。`comparison.csv` 保留與全部 9 個論文模型的參考差異；`implementation_method=PCA` 且 `paper_method=PCA` 才是本次要求的同名比較列。既有 TOPOMA 報告不會被重新命名；沒有 method 欄位的歷史結果仍按 TOPOMA 處理，因此請保留 PCA 的 NPZ 與同名 JSON。
