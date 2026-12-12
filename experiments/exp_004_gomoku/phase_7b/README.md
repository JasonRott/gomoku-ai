# EXP-004 Phase 7B · Final Model Evaluation

基線 `0d430a625e1f1f75e4adae48ff36d6ab2867fd65`。初始 Enhanced DDQN、15 個正式時間點與 latest 都先以正式 manifest 核對檔案 SHA-256，再以 tensor SHA-256 去重。Recovery slots 不參加選模。AZ 2,400 的 SHA-256 沿用已發布的驗證資料。

## 固定題與選模

- Raw 用完整合法集合的 greedy DDQN，動作質量以同集合上 `softmax(Q/0.2)` 計算。Raw+Tactical 依序判斷立即勝、唯一防守及多威脅 best-effort，在安靜局面回到原 DDQN。P0 用 Phase 7A 的 Radius 2、Exact Tactical Filtering、c=1.5、τ=0.2 和零 unknown value，動作質量等於正解的訪問占比。直接決策的質量來自規則選擇分布。對戰皆使用 seeded ties，關閉 noise、temperature 和 guidance。
- 共 69 個既有棋面及 24 個新棋面。新題以 D4 key 與完整 Phase 7 歷史前綴及既有固定棋例做排除。完整合法三層／五層戰術和唯一必要防守經獨立座標掃描再次核對。未知局面不計 accuracy 或 exact value error。防守動作可保證避免指定 horizon 的敗局，仍不能僅憑此結論給出局面 Value。Raw Q 的裁切最大值誤差及已證明勝著的未裁切 action-Q 誤差各自保存。
- 所有時間點以同兩個開局、兩個顏色對初始 Raw／P0。先按相應模式的對戰得分，再依新固定題、全部固定題的命中與時間點排序。凍結最多三組，保留 Raw nominee、P0 nominee 與 latest。主要 Holdout 使用 20 個 D4 互異的開局，含空盤、集中、分散和非立即戰術中局，每個開局交換先後手。A/B 訓練樣本與 Holdout 戰績分開呈現。

## 搜尋資源與比較口徑

- 固定 512 對戰用跨局 batch 20，Raw 策略仍以原生 greedy 決策。固定模擬數的逐手 latency 可能含 batch 等候。另以 batch 1 測暖機 Raw／Raw+Tactical 的實際決策時間。等時間 0.1／1／5 秒對戰逐局 batch 1。Alpha-Beta 固定模擬預算 cohort 採獨立 1,000-node 上限。節點數與模擬數分別保存。
- 128／512／1,024／2,048／4,096 的固定棋面從同樹讀快照。對戰比較共同開局子集的 512、2,048，並用新權重在少量固定題覆核 PV。絕對時間用實際策略呼叫及完成量，保留 cooperative deadline 的超額。
- R2 以同一 evaluator 保留樹，名義增量 B 的先前權重上限為 κB，κ=0.25。完整 B 次後先前占比不超過 20%。1 秒 Reuse 比較以名義 B=512 進行折扣，截止時保存實際占比。Forced Move Pre-search 獨立計費。Memory 使用有效樹的 NumPy arrays payload，不包含 Python 鏈結物件及整個程序的 VRAM。
- WDL 對相同 opening／seed 的兩色配對整組重抽。同一比較中跨開局出現的相同棋譜合併到同一 bootstrap 單位。區間為 score 的 95% 描述性 percentile bootstrap，只有一個 cluster 時省略。Relative Elo 只在相同 cohort 的連通成分擬合，每成分中心設 1,000。相同 policy seats 與完整棋譜的重複列先去重。

## 重跑

```powershell
$W = 'tmp/exp004_phase7b'
$M = 'experiments.exp_004_gomoku.phase_7b'
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
conda run --no-capture-output -n jason-research python -m "$M.experiment" --output $W
conda run --no-capture-output -n jason-research python -m "$M.experiment" --output $W --native-only
conda run -n jason-research python -m "$M.report" --work $W --output experiments/exp_004_gomoku/phase_7b/results
```

固定批次與逐局寫入 SQLite。相同 manifest、棋例與排程可接續。主研究計時可直接從原始記錄和 launcher 退出資訊取得。[正式結果](results/report.md)
