# TOPOMA 關鍵方法實作

依本專案 PDF《TOPOMA: Time-Series Orthogonal Projection Operator with Moving Average for Interpretable and Training-Free Anomaly Detection》（PAKDD 2024）實作核心偵測方法。僅需 CPU，沒有神經網路訓練；正常訓練集僅用於 §4.2 的標準化。

## 章節、程式與流程圖

`src/` 根目錄保留 `main.py` 作為偵測入口，其他程式依功能分類（`__init__.py` 為 Python 套件宣告）：

```text
src/
├── main.py
├── __init__.py
├── step1/          # 載入、前處理、SWaT／WADI 資料準備
├── step2/          # 投影與異常分數
├── step3/          # 自適應門檻
├── step4/          # 偵測流程與評估
├── PCS/            # PCA 基準模型
├── experiments/    # 門檻更新變體、v0/v1 對照、前處理實驗
├── analysis/       # 論文結果比較、Recall 診斷
├── plot/           # 圖表與自動產圖
├── utils/          # 設定驗證、結果目錄管理、logging
└── tests/          # 自動化測試
```

`script/*.sh` 的執行方式不變。直接執行 Python 模組時，門檻變體入口改為 `python -m src.experiments.threshold_update`，論文比較改為 `python -m src.analysis.compare_results`；參數不變。測試使用 `python -m unittest discover -s src/tests`。

| 路徑 | 對應章節 | 內容 |
|---|---|---|
| `src/step1/data.py` | §3.1、§4.2 的輸入／前處理 | 載入資料、標籤編碼、測試集降採樣、train-only 標準化 |
| `src/step1/swat.py` | 官方 SWaT 原始資料 | Excel header 辨識、感測器對齊、原始粒度快取與來源驗證；提供 Step 1 CLI |
| `src/step2/projection.py` | §3.2 | 式 (2) 投影算子、式 (4) 移動平均、式 (5) 分數 |
| `src/step3/threshold.py` | §3.3 | 式 (6)(7) 均值／變異數、式 (8) 自適應門檻 |
| `src/step4/detector.py` | Algorithm 1 與 §4.2 | 因果逐點偵測、Precision / Recall / F1 |
| `src/main.py` | 統一接口 | CLI、串接各 step、儲存結果 |
| `config.json`、`src/utils/config.py` | 實驗設定 | 模型超參數與降採樣設定、格式驗證 |
| `src/analysis/compare_results.py`、`src/step4/evaluation.py` | §4.2 結果比較 | 從標籤／預測重算指標，與論文 CSV 比較 |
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

腳本會讀取已向 iTrust 取得、放在 `data/SWaT/Physical/` 的官方 Excel，建立／驗證 `data/SWaT/official_v0/` 原始粒度快取，再執行測試資料 10 合一與偵測；不再自動下載 SensitiveHUE 版本。首次 Excel 轉換需數分鐘，後續以 SHA-256 驗證快取後重用。資料準備只在 `data/SWaT/official_v0/` 產生資料與 manifest，不在 `result/` 建立目錄。偵測和比較各自建立獨立時間戳記資料夾，後綴為 `_detect` 或 `_compare`（以台北時間命名）。同秒發生名稱衝突時會等待下一個可用秒數，既有結果不會被覆寫。例如：

```text
result/20261010_094500_detect/
├── detection.npz       # 預測、分數、門檻、標籤與標準化統計
├── detection.json      # 指標、模型參數與來源
├── config.json         # 本次模型、前處理與 logging 設定快照
├── run.json            # 開始/結束時間、耗時、狀態、CLI 參數、Python 路徑
└── logs/detect.log     # 進度、下載輸出、結果與失敗 traceback
```

可用 `--output-root result/my_experiments` 改變父資料夾，程式仍會在其下自動建立時間戳記資料夾。直接執行 Python 入口也使用相同規則。舊版直接存於 `result` 的結果保持原狀。

快速跑前 2,000 筆原始測試資料（`--limit` 在降採樣之前套用，因此偵測 200 點；首次仍須完整轉換 Excel）：

```bash
bash script/run_topoma.sh --limit 2000
```

`script` 僅放 shell 腳本，直接使用呼叫端已啟用環境中的 `python`，不啟用或指定 Conda。所有 `.py`（含測試）均放在 `src`。主接口也可直接執行：

```bash
python src/main.py \
  --train data/SWaT/official_v0/train.npy --test data/SWaT/official_v0/test.npz \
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

目前預設使用使用者向 iTrust 取得的官方 SWaT 2015 原始檔：

- `data/SWaT/Physical/SWaT_Dataset_Normal_v0.xlsx`：正常訓練資料。
- `data/SWaT/Physical/SWaT_Dataset_Attack_v0.xlsx`：含正常／攻擊標籤的測試資料。
- 同目錄的 `readme.txt` 說明 Normal v1 是刪除 v0 最初 30 分鐘的版本。預設選 v0、保留全部正常列，不自行裁切；論文未明確指出正常資料版本，此選擇會記錄在 manifest。

只執行原始資料轉換：

```bash
python -m src.step1.swat
# 若選官方 Normal v1，使用另一個輸出目錄以免混用：
python -m src.step1.swat --normal-version v1 --output-dir data/SWaT/official_v1
```

轉換會辨識第二列的正式 header、移除欄名空白、依名稱對齊 51 個感測器，並以 Excel 的 `Normal/Attack` 欄建立標籤（含 `A ttack` 拼寫）。不以攻擊清單 PDF 另外覆蓋原始逐點標籤。輸出 `train.npy`、`test.npz` 與 `preprocessing.json`；NPZ 另保留測試時間戳，manifest 記錄來源／輸出 SHA-256、版本、筆數、欄位與時間戳檢查。遇到缺值或未知標籤直接報錯。舊來源、不同版本、損毀或不完整快取不會被覆蓋。

快取**不降採樣、不標準化**，維度維持 `(time, sensors)`。偵測時 Step 1 的明確順序是：**先將原始測試資料每 10 筆合成 1 筆（感測器中位數、標籤眾數），再用正常訓練資料的每欄均值／標準差標準化測試資料**。正常訓練資料保留原始粒度，供統計量計算；根目錄 `config.json` 設定 `downsample=10`。時間戳若有重複或缺秒，會在 manifest 揭露；依論文每 10 筆分組，不自行插值、排序或改成固定時鐘區間。

2026-11-11 已以 `dm` 環境驗證本次官方檔案：

| 階段 | 筆數 × 感測器 |
|---|---|
| Normal v0 原始訓練資料（不降採樣） | 496,800 × 51 |
| Attack v0 原始測試資料 | 449,919 × 51 |
| 測試資料直接 10 合一 | 44,991 × 51；捨棄尾端 9 筆 |

原始測試異常標籤為 54,621 筆，10 合一後為 5,458 筆。訓練時間戳逐秒連續；測試資料在 `2015-12-31 21:00:36` 至 `21:01:58` 間跳了 82 秒，缺少 81 個秒級觀測，因此跨此缺口的 10 筆視窗不等於連續 10 秒。40 項單元測試、完整原始資料前處理檢查，以及 `run_topoma.sh --limit 2000` 的 200 點偵測銜接均通過；此處未重跑完整模型比較。

歷史實驗使用 [SensitiveHUE 已處理版本](https://github.com/yuesuoqingqiu/SensitiveHUE/tree/master/data/SWaT)：train `(99360, 51)`、test `(89984, 51)`。其聚合方式未確認，與本次官方原始資料不同。`script/download_data.sh` 與 `--download-demo` 僅保留給明確選擇該舊來源的流程，不屬於目前預設入口；舊結果不能當作新資料的結果。

論文 §4.2 設定：測試資料每 10 筆取感測器中位數、標籤眾數；以對應正常訓練資料的每欄均值與標準差做標準化。實作使用輸入訓練集的全部列計算統計量（`ddof=0`），不讀取測試資料估計統計量。常數感測器的除數設為 1。論文未指定平票與尾端處理，本實作選擇標籤平票回傳正常 `0`，不足一組的尾端捨去。NaN/Inf 會回報錯誤，需事先明確處理。

WADI 已透過 CCM-TAD 的公開鏡像取得原始 CSV，驗證每秒一筆與攻擊標籤對齊，並提供明確的缺值處理。來源、SHA-256 與假設見 [data/README.md](data/README.md)。`bash script/run_wadi.sh` 會下載／準備資料，再使用 `configs/wadi/config.json`，按每 10 筆取中位數／標籤眾數執行。官方 [iTrust SWaT / WADI](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/) 也提供申請管道；沒有代填申請。

輸入契約：每列一個時間點、每欄一個感測器；train/test 感測器欄位必須相同且同順序。NPY 不含欄位名稱，程式只能檢查欄數，使用者需確認欄位對應。

- `.npy`：二維 measurements，無內含標籤。
- `.npz`：measurements key 自動辨識 `x/data/test/train`；標籤 key 自動辨識 `y/label/labels/test_label`。可用 `--data-key` 與 `--label-key` 明確指定。標籤為 `0=正常, 1=異常`。
- `.csv`：單列 header，數值感測器欄，選配 `Normal/Attack`、`label` 等標籤欄。忽略 `Timestamp/Date/Time/Row/Row number/Unnamed: 0` metadata；SWaT 的 `A ttack` 可正確辨識。WADI 的 `Attack LABLE...` 欄按 `1=正常, -1=異常` 轉換。未知標籤或非數值感測器會報錯。

CSV loader 不會自動修正版本特有的多列說明 header、缺失感測器或攻擊區間表。官方 SWaT Excel 請先用 `python -m src.step1.swat` 轉換；通用 `load_array()` 仍接受 NPY／NPZ／CSV。獨立標籤檔可與測試陣列組成 `np.savez('test.npz', x=test, y=labels)` 後輸入。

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

歷史 SensitiveHUE 版本（89,984 筆、51 感測器、額外降採樣倍率 1）的結果：Precision `0.465926`、Recall `0.233265`、F1 `0.310886`；偵測 5,400 筆異常。這些數字不是目前官方原始資料流程的結果。官方資料的完整指標須另行執行偵測後取得。

## 與論文數字比較

原表轉錄：[docs/paper_table1.csv](docs/paper_table1.csv)；欄位與單位說明：[docs/comparison.md](docs/comparison.md)。先執行偵測，再把產生的 NPZ 路徑交給比較腳本：

```bash
bash script/compare_results.sh \
  --dataset SWaT \
  --result result/你的時間戳記_detect/detection.npz \
  --data-note 'iTrust 官方 SWaT Normal v0／Attack v0；原始測試每10筆中位數與標籤眾數；正常資料版本及其他細節仍須核對論文'
```

請替換為欲檢查的實際檔案路徑。取得 WADI 執行結果後改用 `--dataset WADI`。比較結果存入 `result/時間戳記_compare/`，含 `logs/compare.log`、`run.json` 及本次使用的 `paper_table1.csv` 快照。可用 `--output-root result/my_comparisons` 指定父資料夾（舊參數 `--output-dir` 現為其別名，也會建立時間戳記子資料夾）。

輸出 `experiment.csv`（重新計算的 P/R/F1、混淆矩陣與來源）、`comparison.csv`（實作 TOPOMA 與同資料集全部 9 個論文方法的差異）、`report.json`（含原執行設定）及 `report.md`（可讀比較表）。F1 保留論文原載值；比較不會更動預測或尋找最佳門檻。

## 兩個資料集的差異分析

準備好 SWaT 與 WADI 後執行 `bash script/analyze_differences.sh`。實驗清單與所有超參數由 `configs/analysis/config.json` 管理；目前 SWaT 使用 `official_v0`，對照原始倍率 1／2／10，epsilon 敏感度以倍率 10 執行。每個實驗各自建立 `_detect` 結果／log，最後建立 `_compare` 的 `analysis.csv`、`analysis.json` 與設定快照。`docs/experiment_analysis.csv` 仍是舊 SensitiveHUE 的歷史結果，不會因切換來源而重標或覆寫。

各實驗的 `diagnostics.json` 包含正常／異常分數與門檻分位數、攻擊事件命中數、數值穩定性檢查。`point_adjusted_diagnostic_only` 僅顯示替代評估法的影響，不取代主表逐點 F1，也不當作論文使用該評估法的證據。分析與限制見 [docs/difference_analysis.md](docs/difference_analysis.md)。

## 自行實作的 PCA 基準（src/PCS）

`src/PCS` 使用 scikit-learn PCA 的重建平方誤差（SPE）偵測異常，並與 Table 1 的 **PCA** 列比較，不冒稱是論文未交代完整細節的同一實作。參數在 `configs/pca/config.json`。預設正常資料前 80% 擬合 PCA 與標準化，後 20% 校準第 99 百分位門檻；保留至少 95% 變異量，測試標籤只用於評估。

資料準備完成後（SWaT 先執行 `python -m src.step1.swat`，PCA 預設讀取 `official_v0`），使用目前啟用的 Python 環境執行：

```bash
python -m pip install -r requirements.txt
bash script/run_pca.sh --dataset SWaT
bash script/run_pca.sh --dataset WADI
```

每次自動建立 `_detect` 結果，隨後呼叫既有 `script/compare_results.sh` 建立 `_compare` CSV／報告／log。比較程式從 detection.json 的 `method` 辨識 PCA；舊 TOPOMA 結果保持相容，不必修改舊檔。請保留 NPZ 與同名 JSON 一起移動。

共用接口亦可只執行偵測：

```bash
python src/main.py --method PCA --config configs/pca/config.json \
  --train data/SWaT/official_v0/train.npy --test data/SWaT/official_v0/test.npz
```

方法、假設與結果見 [docs/pca_comparison.md](docs/pca_comparison.md)，流程圖見 [docs/pca_flowchart.mmd](docs/pca_flowchart.mmd)。此流程沒有 n-fold，也沒有對測試集尋找最佳 threshold。

## Recall 診斷

執行 `python -m src.analysis.diagnose_recall --result result/你的_detect/detection.npz --output-dir result/新的診斷目錄`。輸出完整時間曲線、最大漏報事件圖、逐事件與時間區段 CSV、獨立公式核對與報告；輸出目錄須尚不存在。分段目前以本次 SWaT 的 10,000 點為單位，適用於此次診斷。程式重算原始指標、驗證門檻遞迴，不更改預測或模型設定。事件指降採樣標籤中的連續異常區間。

Normal v0/v1 的受控對照：先執行 `python -m src.step1.swat --normal-version v1`，再執行 `python -m src.experiments.compare_swat_versions --baseline result/你的_v0_detect/detection.npz`。程式核對兩版測試資料完全相同、沿用 v0 的設定快照，另跑 v1 並輸出 `normal_version_compare` 報告與感測器標準化統計量；不自動更換預設訓練版本。

## 門檻更新實驗

`python -m src.experiments.threshold_update --baseline result/你的_detect/detection.npz` 可執行固定暖機1000點、其後只更新預測正常分數的變體。`TOPOMA.detect(..., threshold_update="normal_only", warmup_points=1000)` 提供相同功能；預設 `threshold_update="all"` 仍依原論文更新。

本次官方 v0/v1 實驗的 Recall 均為99.95%，但正常點誤報率分別達96.87%／97.05%，F1降至0.2217／0.2214。這個變體未改善整體偵測，沒有設成預設。由於早期分數尺度低且其後判異常便不吸收分數，門檻容易停留在偏低尺度，形成持續報警與跳過更新的循環；暖機1000點僅為本次固定試驗設定，不能視為一般有效的暖機長度。

後續固定「異常新分數權重減半」的探索對照可用 `--policy slow_anomaly` 執行；同樣先暖機1000點。正常分數維持原更新，異常時均值與變異數的衰減係數改為 `1-(1-alpha)*0.5`。v0 P/R/F1=51.23%/45.24%/0.4805；v1=60.54%/52.62%/0.5630。誤報數分別由1665增至2350、1529增至1872。這是看過前一變體結果後，在同一測試集上的方法探索，不能宣稱獨立泛化驗證或論文重現；預設仍為 `all`。

`slow_anomaly` 的異常更新倍率可用 `--anomaly-update-weight` 指定，預設 `0.5`，有效範圍 `[0, 1]`。這是新分數權重的倍率，不是 alpha 本身：有效 alpha 為 `1-(1-alpha)*倍率`，分別套用於均值和變異數。`0` 等同 `normal_only`，`1` 等同原始完整更新；正常分數及前 1000 點仍完整更新。

```bash
python -m src.experiments.threshold_update \
  --baseline result/20261112_004756_detect/detection.npz \
  --policy slow_anomaly --anomaly-update-weight 0.25
```

倍率保存在該次執行紀錄、`detection.json` 與 `report.md`；baseline 的 config 快照仍提供基礎 alpha。`normal_only` 不接受此參數，以免指定值被忽略。

## 畫圖模組（src/plot）

TOPOMA、PCA 偵測與門檻變體實驗會在偵測完成後自動畫圖，放在**同一次實驗資料夾的 `plots/`**，不必另外執行畫圖指令。門檻變體的圖包含指定 baseline；v0/v1 比較也會在比較資料夾內產生圖。

```text
result/<時間戳>_threshold_experiment/
├── detection.npz
├── detection.json
├── config.json
├── report.md
├── logs/
└── plots/
    ├── timeline.png
    ├── largest_misses.png
    ├── metrics.png
    ├── score_vs_threshold.png
    ├── score_distributions.png
    ├── strategies_over_time.png
    ├── metrics_over_time.png
    ├── window_metrics.csv
    ├── sources.json
    └── plots.json
```

實際時間圖與每 6 小時統計需要來源時間戳；缺少時間戳時仍輸出索引時間線及數值關係圖。沒有真實標籤時只畫分數與門檻。`plots.json` 記錄可用資料；畫圖成功後才將實驗標記完成，若畫圖失敗，已保存的偵測結果仍會保留。資料準備不產生圖。既有實驗可用下方獨立指令補畫。

畫圖集中於 `src/plot/`：`timeline.py` 畫分數／門檻／標籤時間線，`events.py` 畫漏報最多的標籤區間，`comparison.py` 畫 Precision、Recall、F1 與正常點誤報率。`common.py` 負責結果驗證與圖檔保存；`__main__.py` 提供獨立 CLI。`diagnose_recall.py` 共用這些函式。

```bash
conda activate dm
python -m src.plot \
  --result result/20261112_003555_threshold_experiment/detection.npz \
  --compare result/20261111_183541_detect/detection.npz \
            result/20261111_185505_threshold_experiment/detection.npz \
  --output-dir result/my_plots
```

`--compare` 可省略；`--top-k 4` 指定最多顯示幾段漏報區間。輸出目錄須尚不存在，會產生 `timeline.png`、`largest_misses.png`、`metrics.png` 與 `sources.json`。讀取既有結果，不重新偵測；時間線與事件圖只畫 `--result` 指定的主要結果，指標圖包含比較結果。橫軸是評估點索引，不把資料缺秒誤畫成連續秒數。圖中文字採英文，避免環境缺少中文字型。比較不同結果時應自行確認資料與評估協定可比，來源與重算指標保存在 sources.json。

進一步畫實際時間與數值關係：

```bash
python -m src.plot.relationships \
  --result result/20261111_183541_detect/detection.npz \
           result/20261111_185505_threshold_experiment/detection.npz \
           result/20261112_003555_threshold_experiment/detection.npz \
  --window-hours 6 --output-dir result/my_relationship_plots
```

需能從結果的 `test_path`（或變體的 `baseline`）讀到原始測試時間戳。程式核對各結果標籤與時間軸一致，產生 `metrics_over_time.png`、`strategies_over_time.png`、`score_vs_threshold.png`、`score_distributions.png`，以及逐時間區段指標 `window_metrics.csv` 和來源 `sources.json`。輸出目錄須尚不存在。區段無實際異常時Recall留空，無預測異常時Precision留空，無正常點時誤報率留空。
