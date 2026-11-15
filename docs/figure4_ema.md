# 圖 4 EMA 分支整合說明

本包是新增檔案的整合包，不是完整專案。將 src、script、configs、docs 的內容放進團隊專案同名資料夾。不要取代整個資料夾。本包不含資料、虛擬環境或舊版模型核心。

## 執行

在專案根目錄執行：

```powershell
python -m pip install -r requirements-figure4.txt
python script/plot_figure4_ema.py
```

資料不在專案內時：

```powershell
python script/plot_figure4_ema.py --data "D:\master_1_1\datamining\Data-Mining-Final-core\data\WADI"
```

輸出預設 result/figure4_ema_without_2B_AIT_002_PV。再次執行請以 --output 指定另一個空資料夾，避免覆蓋。

## 固定實驗定義

- 排除 2B_AIT_002_PV，從 127 欄變為 126 欄，不更動原始 NPZ。
- 僅產生 EMA 解釋，不產生 local 版本。
- 原始輸入需要 test.npz 的 x/y、train.npy，以及 preprocessing.json 的 sensor_names。必須是尚未降採樣與標準化的 127 欄資料。不能直接放入已降採樣或已標準化資料！
- 每 10 筆取中位數；標籤多數決，平手為正常；最後不足 10 筆捨去。
- 使用全部正常訓練資料平均與母體標準差；零標準差除數設 1。保留輸入既有缺值政策，不另裁切啟動期。
- M=5、p=.1、alpha/alpha_mean/alpha_variance=.9999、L-infinity、epsilon=1e-8。
- 以全段 argmax 選時間點，不以標籤選點。比較評分 x[t] 與 x[t+1] 時的 EMA 矩陣，後者納入 x[t]。
- 以 abs(diag(after-before)) 排序，平手維持原欄順序。CSV 同時記錄排除後索引與原始索引。
- (c) 自動色階供細節分析，另附固定 0–0.8 色階作論文比較；兩者矩陣數值完全相同。

這是 126 欄消融／對照實驗，不是原論文 127 欄的精確重現。矩陣快照、epsilon、缺值、零變異與降採樣邊界是實作選擇。公式 (4) 與其後文字展開的權重次序不一致時，依公式 (4)。對角線排名不是已證實的攻擊源頭。

## 與組員的介面

本模組呼叫既有 src.step4.TOPOMA、src.step2.update_operator/anomaly_score、src.step3.AdaptiveThreshold，不修改核心。取得矩陣時重新播放至峰值下一步，逐步核對與共同偵測器的分數一致；不需要為 detector.py 加 capture_indices。

目前相容性測試以本機 Data-Mining-Final-core 為準，尚未驗證 GitHub q2-startup 最新版。若該分支改了模型介面或資料前處理，需整合後確認。此入口仍使用自己的原始資料載入與標準化流程，不會自動套用組員的啟動期設定。

## 分支與提交

先在真正的 Git clone 目錄執行 git status，確保沒有未處理的修改。以下假設團隊共同基底仍是 gen-by-codex：

```powershell
git fetch origin
git switch -c feat/figure4-ema origin/gen-by-codex
```

再複製本包新增檔案，執行驗證後：

```powershell
git add src/figure4_ema.py script/plot_figure4_ema.py configs/figure4_ema.json docs/figure4_ema.md requirements-figure4.txt
git diff --cached --stat
git commit -m "Add WADI Figure 4 EMA interpretation experiment"
git push -u origin feat/figure4-ema
```

不要 git add .，避免把 data、.venv 或大型結果一起提交。PR 目標選團隊共同基底，勿直接覆蓋組員分支。

## 結果檢查

整合版完整 WADI 執行曾因環境的 Visual Studio 遙測連線被自動安全審查中止，因此本包尚未完成端到端回歸驗證。以下數值來自先前成功執行的獨立版，不能當成整合版已通過測試。

相同舊資料預期輸出 17280×126，最高分索引 15000，分數約 77.182；EMA 前三名為 2_MCV_007_CO、3_AIT_003_PV、3_AIT_004_PV。這些僅供回歸核對，程式沒有硬編碼選點或排名。若資料或核心變更，不應為符合此結果而改數字。


## Local and EMA comparison update
Both methods now produce c, d, cd, and abcd PNG/SVG files. Local uses Eq. (2) with histories x[t-M:t] and x[t+1-M:t+1]; EMA uses the existing adjacent Eq. (4) snapshots. Both share the same EMA detection scores and peak index, so only the interpretation matrix changes. Rankings contain both operator types. The fixed paper-scale image remains EMA. Default output: result/figure4_local_ema_without_2B_AIT_002_PV.
