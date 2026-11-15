# TOPOMA 關鍵方法實作

依本專案 PDF《TOPOMA: Time-Series Orthogonal Projection Operator with Moving Average for Interpretable and Training-Free Anomaly Detection》（PAKDD 2024）實作核心偵測方法。僅需 CPU，沒有神經網路訓練；正常訓練集僅用於 §4.2 的標準化。

## 章節、程式與流程圖

| 路徑 | 對應章節 | 內容 |
|---|---|---|
| `src/step1/data.py` | §3.1、§4.2 的輸入／前處理 | 載入資料、標籤編碼、測試集降採樣、train-only 標準化 |
| `src/step2/projection.py` | §3.2 | 式 (2) 投影算子、式 (4) 移動平均、式 (5) 分數 |
| `src/step3/threshold.py` | §3.3 | 式 (6)(7) 均值／變異數、式 (8) 自適應門檻 |
| `src/step4/detector.py` | Algorithm 1 與 §4.2 | 因果逐點偵測、Precision / Recall / F1 |
| `src/main.py` | 統一接口 | CLI、串接各 step、儲存結果 |
| `config.json`、`src/config.py` | 實驗設定 | 模型超參數與降採樣設定、格式驗證 |
| `src/compare_results.py`、`src/step4/evaluation.py` | §4.2 結果比較 | 從標籤／預測重算指標，與論文 CSV 比較 |
| `docs/paper_table1.csv` | Table 1 | 9 方法 × 2 資料集的原表數字 |
| [`docs/topoma_flowchart.mmd`](docs/topoma_flowchart.mmd) | 全流程 | `stepX` 大框架、function 小框架、參數／回傳型別、if 與迴圈分支 |

§3.4 是複雜度分析，沒有新增公式方法，因此沒有另造一個「3.4 方法」；`step4` 用於核心方法的串接與 §4.2 評估。式 (1) 的最小化問題由式 (2) 閉式解實現；式 (3) 是式 (5) 的單步形式。未重做論文的比較模型或人工合成攻擊實驗。

流程圖可在支援 Mermaid 的編輯器預覽 `.mmd`，或使用 Mermaid CLI：

```bash
mmdc -i docs/topoma_flowchart.mmd -o docs/topoma_flowchart.svg
```

## 執行

先自行啟用 Python 3.10 以上的虛擬環境，再執行：

```bash
python -m pip install -r requirements.txt
bash script/run_topoma.sh
```

腳本會下載／驗證已處理的 SWaT 資料，再完整執行偵測。每次建立獨立的時間戳記資料夾，格式為 `年月日_時分秒_detect` 或 `年月日_時分秒_compare`（以台北時間命名）。同秒發生名稱衝突時會等待下一個可用秒數，既有結果不會被覆寫。資料已下載時可離線執行。例如：

```text
result/20261010_094500_detect/
├── detection.npz       # 預測、分數、門檻、標籤與標準化統計
├── detection.json      # 指標、模型參數與來源
├── config.json         # 本次模型、前處理與 logging 設定快照
├── run.json            # 開始/結束時間、耗時、狀態、CLI 參數、Python 路徑
└── logs/detect.log     # 進度、下載輸出、結果與失敗 traceback
```

可用 `--output-root result/my_experiments` 改變父資料夾，程式仍會在其下自動建立時間戳記資料夾。直接執行 Python 入口也使用相同規則。舊版直接存於 `result` 的結果保持原狀。

快速跑前 2,000 筆（`--limit` 在額外降採樣之前套用）：

```bash
bash script/run_topoma.sh --limit 2000
```

`script` 僅放 shell 腳本，直接使用呼叫端已啟用環境中的 `python`，不啟用或指定 Conda。所有 `.py`（含測試）均放在 `src`。主接口也可直接執行：

```bash
python src/main.py \
  --train data/SWaT/train.npy --test data/SWaT/test.npz \
  --config config.json --output-root result
```

`python -m src.main` 與 `python src/main.py` 均可使用。完整參數：`python src/main.py --help`。

模型參數統一編輯根目錄 `config.json` 的 `model`，包括 `history_size`、`probability`、三個 alpha、`norm`、`epsilon`；降採樣放在 `preprocessing.downsample`。CLI 不提供模型參數覆寫；可用 `--config path/to/config.json` 選另一份設定。每次輸出的 JSON 都記錄實際設定快照及設定檔路徑，不受日後修改設定檔影響。

## Log 設定與環境

使用 `src/utils/logger.py` 的 `setup_logger` / `close_logger`。`config.json` 中的 `logging` 設定：

```json
{
  "log_level": "INFO",
  "log_dir": "logs",
  "log_to_console": true,
  "console_log_level": "INFO"
}
```

`log_dir` 為每次時間戳記資料夾內的相對路徑。檔案與終端機可以設定不同級別（DEBUG/INFO/WARNING/ERROR/CRITICAL）；`log_to_console=false` 仍會寫入檔案。Log 使用 UTF-8，含台北時間、級別、logger 名稱。一般輸出記為 INFO，stderr 記為 ERROR，失敗會留下 traceback，並在 `run.json` 記錄 `failed`；正常完成記為 `completed`。

Logger 使用 Python 內建的 `logging`、`zoneinfo`，不需要 pip 安裝 logging。`requirements.txt` 提供運算用 NumPy / pandas，並包含 `tzdata`，供沒有系統 IANA 時區資料的環境使用（例如部分 Windows／精簡容器）。使用者自行啟用虛擬環境，腳本不依賴特定 Conda 環境。

## 資料與前處理

已實際下載 [SensitiveHUE 公開提供的 SWaT](https://github.com/yuesuoqingqiu/SensitiveHUE/tree/master/data/SWaT)：train `(99360, 51)`；test `(89984, 51)`；二元標籤 `(89984,)`。來源、大小與 SHA-256 見 [data/README.md](data/README.md)。單獨下載：`bash script/download_data.sh`。

該版本已降採樣，但來源沒有足够資訊證明與 TOPOMA 的前處理完全一致。因此 `config.json` 設定 `preprocessing.downsample=1`，保留既有粒度；其結果是端到端驗證，不能直接宣稱重現 Table 1。

論文 §4.2 設定：測試資料每 10 筆取感測器中位數、標籤眾數；以對應正常訓練資料的每欄均值與標準差做標準化。實作使用輸入訓練集的全部列計算統計量（`ddof=0`），不讀取測試資料估計統計量。常數感測器的除數設為 1。論文未指定平票與尾端處理，本實作選擇標籤平票回傳正常 `0`，不足一組的尾端捨去。NaN/Inf 會回報錯誤，需事先明確處理。

WADI 已透過 CCM-TAD 的公開鏡像取得原始 CSV，驗證每秒一筆與攻擊標籤對齊，並提供明確的缺值處理。來源、SHA-256 與假設見 [data/README.md](data/README.md)。`bash script/run_wadi.sh` 會下載／準備資料，再使用 `configs/wadi/config.json`，按每 10 筆取中位數／標籤眾數執行。官方 [iTrust SWaT / WADI](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/) 也提供申請管道；沒有代填申請。

輸入契約：每列一個時間點、每欄一個感測器；train/test 感測器欄位必須相同且同順序。NPY 不含欄位名稱，程式只能檢查欄數，使用者需確認欄位對應。

- `.npy`：二維 measurements，無內含標籤。
- `.npz`：measurements key 自動辨識 `x/data/test/train`；標籤 key 自動辨識 `y/label/labels/test_label`。可用 `--data-key` 與 `--label-key` 明確指定。標籤為 `0=正常, 1=異常`。
- `.csv`：單列 header，數值感測器欄，選配 `Normal/Attack`、`label` 等標籤欄。忽略 `Timestamp/Date/Time/Row/Row number/Unnamed: 0` metadata；SWaT 的 `A ttack` 可正確辨識。WADI 的 `Attack LABLE...` 欄按 `1=正常, -1=異常` 轉換。未知標籤或非數值感測器會報錯。

CSV loader 不會自動修正版本特有的多列說明 header、缺失感測器、攻擊區間表或 Excel；這些需先整理。獨立標籤檔可與測試陣列組成 `np.savez('test.npz', x=test, y=labels)` 後輸入。

## 公式與實作選擇

`X` 的形狀為 `(N, K)`，其中 `K=min(M,t-1)`；外部資料則為 `(L,N)`。

```text
式 (2)   P = X (XᵀX + epsilon I)⁻¹ Xᵀ
式 (4)   O₀ = I
         Oₜ₋₁ = alpha Oₜ₋₂ + (1-alpha) P
式 (5)   sₜ = ||Oₜ₋₁ xₜ - xₜ||
式 (6)   mu_new = alpha_mean mu_old + (1-alpha_mean) s
式 (7)   var_new = alpha_variance var_old
                   + (1-alpha_variance)(s-mu_new)(s-mu_old)
式 (8)   threshold = mu + sqrt(var / (2p))
決策      yₜ = 1 if sₜ > threshold else 0
```

投影透過薄 SVD 計算等價形式 `U diag(s²/(s²+epsilon)) Uᵀ`，避免大數值歷史使 `XᵀX + epsilon I` 中的 epsilon 被浮點捨入而造成奇異矩陣。論文僅稱 epsilon 是小常數，本實作預設 `1e-8` 並可調整。加入 ridge 後的算子、以及多個算子的移動平均，一般不再是嚴格冪等的正交投影。

式 (4) 的完整三分支集中於 `src/step2/projection.py` 的 `update_operator(previous, history, history_size, alpha, epsilon)`，回傳 `(N,N)` 的移動平均算子：`t=1` 回傳單位矩陣；`1<t<M+1` 用全部已見歷史建立 `O'`；`t≥M+1` 用最近 M 筆建立 `O`。後兩者都呼叫 `moving_average_operator()`。`step4` 僅提供不含當前觀測的歷史並呼叫此方法。

式 (4) 的 alpha 乘上舊算子；論文式 (5) 下方的文字展開把兩個係數對調，本實作依正式式 (4)。第一筆算子為單位矩陣，分數與門檻皆為 0，回傳正常。歷史只含當前時間之前的觀測；門檻只含之前的分數。程式將統計更新放在本筆決策之後，等價於 Algorithm 1 在下一筆開始時吸收前一筆分數。異常分數仍會進入後續統計，符合原演算法。

核心 `TOPOMA` 類別預設為 Algorithm 1 的 `alpha=.95, alpha_mean=alpha_variance=.999, norm=L2`；CLI 與實驗腳本從 `config.json` 載入完整參數，目前為 §4.2 的 `M=5, p=.1, alpha=alpha_mean=alpha_variance=.9999, norm=L∞`。

式 (8) 的機率解釋依賴論文的分布對稱假設與估計矩；對任意實際資料，`p` 不是經驗誤報率保證。API 目前接受整個陣列並因果地逐點處理，每次 `detect()` 都重新初始化。運算狀態空間為 `O(N²+NM)`；批次輸入／輸出另占 `O(LN)`／`O(L)`。按論文 `N≥M` 的設定，每筆主要計算約 `O(N²M)`。

## 結果與驗證

NPZ：`predictions`、`scores`、`thresholds`、標準化 `mean/scale`，有標籤則加 `labels`。同名 JSON 保存超參數、資料路徑、樣本數與逐點 Precision / Recall / F1，沒有 point adjustment 或以標籤選門檻。

```bash
python -m unittest discover -s src/tests -v
```

測試包含解析可得的投影與分數、重複／零歷史矩陣、不同衰減係數的變異數遞迴、前三步手算、因果性、嚴格門檻比較、train-only 標準化、降採樣平票／尾端、NPZ 與 SWaT/WADI CSV 標籤。

本次完整下載版本（89,984 筆、51 感測器）執行結果：Precision `0.465926`、Recall `0.233265`、F1 `0.310886`；偵測 5,400 筆異常。因資料版本／降採樣不同，以上僅記錄本專案實際執行結果。

## 與論文數字比較

原表轉錄：[docs/paper_table1.csv](docs/paper_table1.csv)；欄位與單位說明：[docs/comparison.md](docs/comparison.md)。先執行偵測，再把產生的 NPZ 路徑交給比較腳本：

```bash
bash script/compare_results.sh \
  --dataset SWaT \
  --result result/你的時間戳記_detect/detection.npz \
  --data-note 'SensitiveHUE 已處理 SWaT；保留現有粒度；與論文前處理未確認一致'
```

請替換為欲檢查的實際檔案路徑。取得 WADI 執行結果後改用 `--dataset WADI`。比較結果存入 `result/時間戳記_compare/`，含 `logs/compare.log`、`run.json` 及本次使用的 `paper_table1.csv` 快照。可用 `--output-root result/my_comparisons` 指定父資料夾（舊參數 `--output-dir` 現為其別名，也會建立時間戳記子資料夾）。

輸出 `experiment.csv`（重新計算的 P/R/F1、混淆矩陣與來源）、`comparison.csv`（實作 TOPOMA 與同資料集全部 9 個論文方法的差異）、`report.json`（含原執行設定）及 `report.md`（可讀比較表）。F1 保留論文原載值；比較不會更動預測或尋找最佳門檻。

## 兩個資料集的差異分析

準備好 SWaT 與 WADI 後執行 `bash script/analyze_differences.sh`。實驗清單與所有超參數由 `configs/analysis/config.json` 管理，包括原始設定、降採樣對照與 epsilon 敏感度；每個實驗各自建立 `_detect` 結果／log，最後建立 `_compare` 的 `analysis.csv`、`analysis.json` 與設定快照。

各實驗的 `diagnostics.json` 包含正常／異常分數與門檻分位數、攻擊事件命中數、數值穩定性檢查。`point_adjusted_diagnostic_only` 僅顯示替代評估法的影響，不取代主表逐點 F1，也不當作論文使用該評估法的證據。分析與限制見 [docs/difference_analysis.md](docs/difference_analysis.md)。

## 自行實作的 PCA 基準（src/PCS）

`src/PCS` 使用 scikit-learn PCA 的重建平方誤差（SPE）偵測異常，並與 Table 1 的 **PCA** 列比較，不冒稱是論文未交代完整細節的同一實作。參數在 `configs/pca/config.json`。預設正常資料前 80% 擬合 PCA 與標準化，後 20% 校準第 99 百分位門檻；保留至少 95% 變異量，測試標籤只用於評估。

資料已由既有腳本準備完成後，使用目前啟用的 Python 環境執行：

```bash
python -m pip install -r requirements.txt
bash script/run_pca.sh --dataset SWaT
bash script/run_pca.sh --dataset WADI
```

每次自動建立 `_detect` 結果，隨後呼叫既有 `script/compare_results.sh` 建立 `_compare` CSV／報告／log。比較程式從 detection.json 的 `method` 辨識 PCA；舊 TOPOMA 結果保持相容，不必修改舊檔。請保留 NPZ 與同名 JSON 一起移動。

共用接口亦可只執行偵測：

```bash
python src/main.py --method PCA --config configs/pca/config.json \
  --train data/SWaT/train.npy --test data/SWaT/test.npz
```

方法、假設與結果見 [docs/pca_comparison.md](docs/pca_comparison.md)，流程圖見 [docs/pca_flowchart.mmd](docs/pca_flowchart.mmd)。此流程沒有 n-fold，也沒有對測試集尋找最佳 threshold。

## Q1 WADI

[WADI A1／A2 原版與對數壓縮實驗](docs/q1-wadi.md)
[Figure 4 Local／EMA 圖表與執行方式](docs/figure4_ema.md)
