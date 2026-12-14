# TOPOMA 異常偵測實驗

TOPOMA（PAKDD 2024）的異常偵測實作，包含論文圖 3、圖 4，以及 SWaT 和 WADI 的比較實驗。[期末報告圖表與數據](report/README.md)

## 安裝與執行

在專案根目錄用 Python 3.11 建立環境。圖 3 的合成資料由程式依論文插圖產生，可以直接執行。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.main reproduce figure3
```

執行後，終端機的 `Results:` 會列出這次產生的 `report/README.md`。圖 3 的訊號與異常分數在 `figure3/fig3ab.png`。預設設定下，`figure3/overall_metrics.csv` 應為 TP 43、FP 39、FN 64，F1 約 0.4550。

## 實驗指令

指令格式為 `python -m src.main reproduce <實驗名稱>`。輸出路徑以該次執行的 `report/` 為準。

| 實驗項目 | 實驗名稱 | 資料集 | 主要輸出檔案 |
|---|---|---|---|
| 圖 3 合成資料異常偵測 | `figure3` | 程式產生的合成資料 | `figure3/fig3ab.png`、`figure3/events.csv` |
| 圖 4 異常分數峰值與感測器排名 | `figure4` | WADI | `figure4/summary.json`、`figure4/sensor_ranking.csv` |
| 正常參考資料版本與門檻更新權重比較 | `swat-weights` | SWaT v0、v1 | `swat-weights/paper_comparison.csv`、`swat-weights/weights.csv` |
| 啟動期的誤報與漏報分析 | `swat-warmup` | SWaT v0 | `swat-warmup/warmup.csv` |
| 門檻更新權重、極值壓縮與啟動期分析 | `wadi` | WADI | `wadi/weight.csv`、`wadi/compression.csv`、`wadi/warmup.csv` |

書面報告的啟動期比較表使用 `swat-warmup` 和 `wadi` 兩次執行的 `warmup.csv`。`n` 表示偵測後改判為正常的起始視窗數。兩份表依相同的 `n` 比較誤報、漏報與 F1。

## SWaT 與 WADI 資料

將原始檔放在下表的目錄，程式會自動轉檔。SWaT 2015 可向 [iTrust](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/) 申請。WADI 2017 的四個檔名沿用 [CCM-TAD 鏡像](https://usf.box.com/s/rov7qj1234o6yxzgnj41mpj0560bvtqe)。

| 來源 | 預設目錄 | 原始檔案 |
|---|---|---|
| SWaT | `data/SWaT/Physical/` | `SWaT_Dataset_Normal_v0.xlsx`、`SWaT_Dataset_Normal_v1.xlsx`、`SWaT_Dataset_Attack_v0.xlsx` |
| WADI | `data/WADI/` | `WADI_14days.csv`、`WADI_attackdata.csv`、`WADI_attacklabels.csv`、`Attack_label.csv` |

使用已轉檔的資料時，每個資料集或版本須包含同一次轉檔產生的 `train.npy`、`test.npz` 和 `preprocessing.json`。SWaT v0、v1 分別置於 `data/SWaT/official_v0/` 和 `data/SWaT/official_v1/`，WADI 置於 `data/WADI/`。若 WADI 舊版快取缺少校驗資訊，且同一目錄有完整原始檔，程式會在本次執行目錄重新轉檔。

兩組資料都就位後，執行全部五組實驗。

```bash
python -m src.main reproduce all
```

`--data-root` 指定包含 `SWaT/` 和 `WADI/` 的父目錄，`--output-root` 指定結果目錄。以下範例使用 `/Volumes/Datasets/SWaT/` 和 `/Volumes/Datasets/WADI/`。

```bash
python -m src.main reproduce all --data-root /Volumes/Datasets --output-root result/reproduce
```

## 測試與日誌

每次執行各有獨立目錄。比對圖表時，部分 SWaT 啟動期圖的標題會隨執行時間改變。
缺檔訊息會顯示在終端機。若實驗中途失敗，子程式的紀錄在 `Run directory` 下的 `work/<實驗名稱>/commands.log`。
單元測試指令為 `python -m unittest discover -s src/tests -q`。

## 程式與方法

- 合成資料與感測器定位見[圖 3 程式](src/experiments/figure3/)、[圖 4 程式](src/experiments/figure4.py)及兩者共用的[投影矩陣快照](src/analysis/operator_snapshots.py)。
- [WADI 權重與壓縮實驗](src/experiments/wadi.py)和[啟動期分析](src/experiments/startup/)各有獨立入口。
- 方法說明見[偵測流程](docs/topoma_flowchart.mmd)、[論文 Table 1 對照](docs/comparison.md)、[PCA 基準](docs/pca_comparison.md)及[圖 4 的矩陣比較](docs/figure4_ema.md)。
