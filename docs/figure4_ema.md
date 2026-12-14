# 圖 4 的 WADI 感測器定位實驗

在專案根目錄執行 `python -m src.main reproduce figure4`。圖 (a) 是 WADI 的感測器讀值與異常標籤，圖 (b) 是異常分數和門檻。圖 (c) 顯示最高分前後投影矩陣的變化，圖 (d) 畫出對角線變化最大與最小的感測器。[圖表與感測器排名](../report/README.md)

`train.npy`、`test.npz` 和 `preprocessing.json` 須使用相同的 127 欄順序。圖 4 排除 `2B_AIT_002_PV`，其餘 126 欄依時間順序每 10 筆測試讀值聚合一次，再用正常訓練資料的統計量做標準化、計算 EMA 異常分數。

局部算子（Local）比較峰值前後兩個相鄰的 5 筆視窗。移動平均算子（EMA）則比較納入峰值觀測前後的矩陣。兩種算法都依對角線變化的絕對值排列感測器。

論文未指定確切的矩陣比較時點。本次重現在零起算索引 15,000 達到最高分。EMA 的變化量在論文使用的 0–0.8 色階下難以辨識，完整輸出另提供自動縮放色階的圖。WADI 壓縮實驗使用全部 127 欄，詳見 [WADI 實驗說明](../experiments/wadi/README.md)。

若要保留矩陣快照或指定設定檔，可直接執行 `python -m src.experiments.figure4 --data-dir data/WADI --output-dir result/figure4-detail`。輸出目錄須為新目錄或空目錄。預設輸出 11 張 PNG、對應的 SVG、矩陣快照、排名及設定。加上 `--report-only` 會產生六張報告用 PNG、排名及摘要。

`summary.json` 記錄排除欄位、資料筆數、模型參數、峰值與排名摘要。`sensor_ranking.csv` 的 `sensor` 為感測器名稱，`sensor_index` 為排除欄位後的索引，`original_sensor_index` 為原始欄位索引。兩種索引皆從 0 起算。
