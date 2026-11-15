# SWaT / WADI：公式核對、差異分析與修正紀錄

> 本文及 `experiment_analysis.csv` 是 2026-10-13 的歷史實驗，SWaT 使用 SensitiveHUE 已處理資料。2026-11-11 起預設入口改用官方 Excel 的 `official_v0` 快取與直接 10 合一；目前 analysis 設定也改用官方資料。下列舊數字、倍率解釋與當時保留 downsample=1 的決策不代表新流程結果。

## 結論與比較範圍

2026-10-13 完成六組預先設定的實驗。模型皆採 §4.2：`M=5, p=0.1, alpha=alpha_mean=alpha_variance=0.9999, norm=linf`；epsilon 預設 `1e-8`，另做一組 `1e-4` 敏感度檢查。沒有使用測試標籤選門檻或搜尋最佳參數。

論文原表：[paper_table1.csv](paper_table1.csv)；本次結果：[experiment_analysis.csv](experiment_analysis.csv)。CSV 的 P/R/F1 與差值均為 0–1 比例。完整未取捨實驗清單、設定快照、論文原表快照與 log 位於 [20261013_001029_compare](../result/20261013_001029_compare/analysis.csv)。

以下 P/R 是百分比，F1 是 0–1；ΔF1 = 實作 − 論文。論文的 F1 僅有兩位小數。

| 資料與處理 | Precision % | Recall % | F1 | 論文 F1 | ΔF1 |
|---|---:|---:|---:|---:|---:|
| SWaT：保留已處理資料粒度 | 46.5926 | 23.3265 | 0.310886 | 0.37 | −0.059114 |
| SWaT：額外降採樣 2 倍 | 50.4524 | 30.0781 | 0.376879 | 0.37 | +0.006879 |
| SWaT：額外降採樣 10 倍，僅敏感度對照 | 21.3548 | 86.3510 | 0.342415 | 0.37 | −0.027585 |
| SWaT：額外 2 倍，epsilon=1e-4 | 50.4530 | 30.0409 | 0.376589 | 0.37 | +0.006589 |
| WADI：原始每秒一筆，未降採樣對照 | 17.5715 | 12.2336 | 0.144246 | 0.28 | −0.135754 |
| WADI：按論文每 10 筆取中位數／標籤眾數 | 12.6539 | 44.4221 | 0.196970 | 0.28 | −0.083030 |

SWaT 論文 P/R 為 `24.57% / 73.36%`；WADI 為 `19.66% / 46.53%`。即使 SWaT 額外降採樣 2 倍後 F1 接近，P/R 仍明顯不同，不能當作已重現論文。WADI 的論文粒度結果中，P 少 `7.0061` 個百分點、R 少 `2.1079` 個百分點；混淆矩陣為 TP=442、FP=3051、FN=553、TN=13234，主要剩餘差距是誤報較多。

## Eq. (4) 是否漏實作？

沒有漏掉：原本 `moving_average_operator()` 已計算 `alpha * previous + (1-alpha) * current`；`TOPOMA.detect()` 用單位矩陣初始化、`max(0,index-M):index` 選歷史，因此也包含初始／短視窗／完整視窗分支。只是分散於 step2 和 step4，不易直接對照論文。

現在將完整 Eq. (4) 集中到 [src/step2/projection.py](../src/step2/projection.py) 的 `update_operator(previous, history, history_size, alpha, epsilon)`：

| 論文條件，t 從 1 開始 | 程式分支，K 為傳入的過去筆數 | 回傳 |
|---|---|---|
| t=1 | K=0 | 單位矩陣 I |
| 1<t<M+1 | 0<K<M | alpha × 舊算子 + (1-alpha) × O'，使用全部已有歷史 |
| t≥M+1 | K≥M | alpha × 舊算子 + (1-alpha) × O，使用最近 M 筆 |

歷史不包含當前觀測 x_t。`step4` 只負責串接；`alpha` 仍作用在舊算子。論文 Eq. (5) 後的文字展開將兩個權重對調，本實作依正式 Eq. (4)，不是依那段矛盾文字。

新增解析手算測試覆蓋三分支、t=M+1 邊界、滑動視窗，以及與整理前演算法的等價性。這次重構不是提升 F1 的修正；SWaT 重跑預測／指標不變。流程圖同步更新：[topoma_flowchart.mmd](topoma_flowchart.mmd)。

## 已確認的數值問題與修正

舊 Eq. (2) 使用 `X @ solve(X.T @ X + epsilon*I, X.T)`。WADI 原始秒級測試在 index=78578 附近發生 `LinAlgError: Singular matrix`。歷史含約 5.5 萬的標準化數值，Gram 矩陣量級約 9e9，`1e-8` 的 ridge 小於相應 float64 間距，會被捨入掉；理論上正則化可逆不代表這個數值實作仍可解。

修正為薄 SVD：若 `X=U diag(s) Vᵀ`，則 Eq. (2) 等價於 `U diag(s²/(s²+epsilon)) Uᵀ`。以 `s/hypot(s,sqrt(epsilon))` 的平方計算權重，避免直接平方的溢位。沒有改變模型 epsilon、Eq. (4) 權重或判斷門檻。

加入大數值重複歷史測試，以及良態矩陣上與 Eq. (2) 直接求解的一致性測試。修正後 WADI 172,801 筆與降採樣 17,280 筆都能完成。秒級資料抽查 134 個歷史視窗，舊求解器有 76 個奇異；10 秒資料抽查沒有奇異，但最大 Gram condition number 約 3.67e12。這是實際修掉的執行可靠性問題；不能以此宣稱消除了和論文的指標差距。

## 可能差異來源：證據與限制

1. **取樣與前處理差異。** SWaT 來源已降採樣，但無法從提供資訊確定其原始倍率／聚合與 TOPOMA 一致。額外 2 倍是敏感度實驗，不是經證實的「原始每 10 秒中位數」；中位數再取中位數通常不等於直接對原始視窗取中位數。保留根目錄 config 的 downsample=1，不因測試 F1 較高而默認改成 2。
2. **EMA 的實際時間尺度不同。** 固定 alpha=.9999 的半衰期約 6931 個時間點；每秒一點約 1.93 小時，每 10 秒一點約 19.25 小時。因此改變粒度同時改變 M 的物理視窗和平均／門檻的記憶長度，並非只減少資料量。WADI 正確按 §4.2 降採樣後 F1 由 0.144246 提升至 0.196970；這兩個結果的評估點集合不同，屬協定對照，不能當作同一評估集上的純演算法增益。
3. **WADI 測試分布與極端感測器值。** `2B_AIT_002_PV` 訓練範圍 8.5196–38.7829、標準差 0.147664；測試最高 8128，train-only 標準化後最高 54982.27。L∞ 對最大的單欄殘差敏感。10 秒結果中，正常點 score 中位數約 5723.69，異常點約 7.11，整體 threshold 中位數約 8534.31，顯示標籤與分數並非簡單分離。這支持調查資料版本／感測器尺度／清理政策；不代表已證明鏡像有錯，也不應為提高 F1 任意刪除此欄。論文 §4.2、Fig.4 本身也提到大量可見感測器擾動不是真實攻擊、造成誤報。
4. **缺值與資料版本尚未完全對齊。** WADI 保留論文所述 127 欄；四欄全缺值設零，其餘採 forward-fill，再以 train mean 補起始缺值。論文沒有明訂此政策。使用的原始鏡像、原始 SHA-256、欄位、缺值數、時間戳核對與政策均記錄於 [data/README.md](../data/README.md) 和 `data/WADI/preprocessing.json`。這仍不等於取得作者使用的精確 split 與清理程式。
5. **標籤與評估方式。** WADI 由攻擊區間重建的 9948 個原始異常點與鏡像逐點標籤完全一致，全部時間戳對齊，因此目前沒有證據指向 0/1 反轉或時間錯位。主指標一律逐點，不做 point adjustment。額外診斷若將「事件內命中一點」展開為整段異常，WADI F1 會變成 0.282318，雖接近論文 0.28，P/R 並不一致，也不能推定論文用的是這個規則；不將它替換成主結果。
6. **epsilon 並非這組 SWaT 差距的主要解釋。** 額外 2 倍降採樣的 epsilon 從 1e-8 改成 1e-4，F1 只從 0.376879 變成 0.376589。這是局部敏感度證據，不是所有資料上的一般結論。

## 重跑與後續核對

環境由使用者自行啟用；腳本不含 conda activate。全部 Python 原始碼與測試位於 src。

```bash
bash script/run_topoma.sh
bash script/run_wadi.sh
bash script/analyze_differences.sh
python -m unittest discover -s src/tests -v
```

實驗清單為 [configs/analysis/config.json](../configs/analysis/config.json)，WADI 單次設定為 [configs/wadi/config.json](../configs/wadi/config.json)。分析流程：[difference_analysis.mmd](difference_analysis.mmd)。每個實驗建立 `YYYYMMDD_HHMMSS_detect`，彙整建立 `_compare`，各自含 run.json 與 log；不覆蓋舊實驗。此次同時保留了修正前失敗的 WADI log，方便稽核。

下一個有意義的核對是作者原始資料版本／標準化前的欄位尺度與清理程式，尤其 WADI 的極端欄位與 SWaT 原始降採樣規則；目前沒有足夠依據再調參就宣稱重現成功。

驗證：29 項單元測試全數通過，三份 `.mmd` 均通過 Mermaid 語法解析；六組完整實驗正常結束。SWaT 保留原粒度的 89,984 個預測與修正前逐點相同。
