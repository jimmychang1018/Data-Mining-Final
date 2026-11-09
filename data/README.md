# 資料來源與實際下載紀錄

2026-10-10 已下載並用 NumPy `allow_pickle=False` 檢查：

| 檔案 | 內容 | 大小（bytes） | SHA-256 |
|---|---|---:|---|
| `SWaT/train.npy` | float32 `(99360, 51)` | 20269568 | `318ecf7f94e406af8ef1f19f0a01d379419a71ad19f42f37c9dc9cb4fd525da8` |
| `SWaT/test.npz` | `x`: float32 `(89984, 51)`；`y`: int64 `(89984,)` | 2123641 | `c82a35df295c620b514d8376f7bf73e9b2364ba1ec56b750ae3c13964c15c457` |

來源：[SensitiveHUE 作者公開提供的 SWaT 前處理版本](https://github.com/yuesuoqingqiu/SensitiveHUE/tree/master/data/SWaT)。
原始下載 URL：

- https://raw.githubusercontent.com/yuesuoqingqiu/SensitiveHUE/master/data/SWaT/train.npy
- https://raw.githubusercontent.com/yuesuoqingqiu/SensitiveHUE/master/data/SWaT/test.npz

來源 README 表示已降採樣並轉為 NumPy 格式，但沒有提供足以確認與 TOPOMA 相同的完整前處理設定。因此預設 `config.json` 使用 `preprocessing.downsample=1`，保留現有粒度；資料僅用於驗證輸入格式、公式實作與端到端執行。不可把測得的 Precision/Recall/F1 宣稱為 TOPOMA Table 1 的重現。

官方 [iTrust 資料申請頁](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/) 提供 SWaT / WADI 申請，需依官方使用條款取得資料。本次沒有代填申請；WADI 使用下述研究專案的公開鏡像。下載的資料已加入 `.gitignore`；其公開可取得性不代表另授予重新散布權利。

重抓命令：`bash script/download_data.sh`。腳本驗證 SHA-256；若本機或來源內容改變會報錯，保留檔案供檢查，不會靜默改用另一份資料。

## WADI 2017 原始 CSV 鏡像

已從 [CCM-TAD 研究專案](https://github.com/Secure-and-Intelligent-Systems-Lab/CCM-TAD) 提供的 [USF Box 資料鏡像](https://usf.box.com/s/rov7qj1234o6yxzgnj41mpj0560bvtqe) 下載並檢查。`CCM_TAD.zip` 大小 428,782,915 bytes，SHA-256：`0ae09c00131baea4173532dc0afc50d1dd779ce7835337afded2930c193c4111`。只解壓四份 CSV，不載入 pickle 或執行壓縮檔內程式。

| 原始檔案 | SHA-256 |
|---|---|
| `WADI/WADI_14days.csv` | `a275bf4f6464d2ea12aa58050d878ed9ac99bbbc084b16d0a6ddfe1c32d052d9` |
| `WADI/WADI_attackdata.csv` | `aff5eede7126352eec8803b1e940936ce7116b47cfc7b0a24d92f411bd24e562` |
| `WADI/Attack_label.csv` | `e0b833578e6d8e499989ae6ea0f9937c0202a63bb3ffc9c17864fcda710237c5` |
| `WADI/WADI_attacklabels.csv` | `8f3f2b329f4562d36a282905f78397264cede8f1cc5d86fb28eb596b0facf3d8` |

原始正常資料 `(1209601, 127)`、測試資料 `(172801, 127)`；已驗證測試時間戳連續、每秒一筆。原始異常標籤共 9,948 筆；區間表重建的標籤與逐點標籤、感測器時間戳完全對齊。

四欄感測器 `2_LS_001_AL`、`2_LS_002_AL`、`2_P_001_STATUS`、`2_P_002_STATUS` 全程缺失：保留欄位，但兩個 split 都設為零。其他缺值先 forward-fill，開頭缺值才用 training mean；不使用未來測試值。本假設是為使資料可計算，論文未提供缺值政策，不能宣稱完全相同前處理。詳細缺值計數與雜湊記錄於 `data/WADI/preprocessing.json`。

```bash
bash script/download_wadi.sh
python -m src.prepare_wadi
bash script/run_wadi.sh
```

`prepare_wadi` 若發現既有輸出會拒絕覆寫；`run_wadi.sh` 在三份準備結果齊全時會重用。WADI 的 `configs/wadi/config.json` 設定每 10 筆取中位數／標籤眾數，符合論文 §4.2 描述的降採樣倍率，得到 17,280 筆測試點。
