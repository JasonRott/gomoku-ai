# EXP-004 Phase 6 · Comparative Evaluation

Phase 6 以 Frozen Checkpoints 評估 11 個代表策略及兩個 Neural Alpha-Beta adapters。保留早期 [Phase 6 Pilot](results/validation.md)。

## 評估設計

- Phase 3 正式棋譜提供 Random、Tactical、Pattern、Original／Enhanced DDQN 1M 及 depth-4、1,000-node Classical Alpha-Beta 的連通對照。
- Phase 5 與 5B 正式棋譜提供 Original AZ 4,000 Pure PUCT、Enhanced AZ 2,400 的 Raw／Pure／Enhanced PUCT 及 C2 等配對。Phase 5B 固定模擬數 128／2,048 各用獨立的 Alpha-Beta 上限 256／1,024 nodes。與 Phase 5 同一設定、開局、seed、座位組合重疊時採 Phase 5B。
- 新戰使用兩個多樣化合法開局、固定 seeds、交換先後手。0.1／1／5 秒逐局 batch 1。原生策略直接決策。新增 128／2,048 固定模擬數的 Pure 對 Enhanced，兩者使用相同模型。Phase 5B 的固定模擬數延遲可能包含跨局 batch 等候。
- Neural AB-P 用 Enhanced AZ 2,400 的 Neural Prior 排序，保留 Pattern leaf。Neural AB-PV 以 round((WIN−1)·v) 做非終局估值。兩者各用一種估值尺度，精確勝敗用 ±WIN。從當前玩家視角做 Negamax，同步反號 Alpha-Beta bounds。根部直接戰術落子計零搜尋，內部勝敗精確回傳，唯一防守限制分支。兩者共用 Radius 2 與 Tactical Filtering。固定題的 AB-Tactical 採相同過濾和 Pattern leaf，保留 Classical Ordering 以隔離排序效應。
- Relative Elo 以 ridge regularization 擬合可比較且連通的 cohorts，各成分均值定為 1,000。WDL 區間使用開局及 seed 為 cluster。WDL Matrix 以「—」標記缺場。

## 重跑

```powershell
$W = 'tmp/exp004_final'
$M = 'experiments.exp_004_gomoku.phase_6'
conda run --no-capture-output -n jason-research python -m "$M.comparative" --output "$W/comparative"
conda run --no-capture-output -n jason-research python -m "$M.comparative" --neural --output "$W/neural"
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
conda run -n jason-research python -m "$M.comparative_report" --work $W --output experiments/exp_004_gomoku/phase_6/results/comparative
```

逐局寫入 SQLite，使用相同設定可繼續。Equal-time 使用合作式 deadline。單次模型推論或節點處理可能使實際決策略超過設定時間。正式報告保存延遲、深度、超額與 fallback。5 秒組的局數及開局覆蓋有限。

[正式研究報告](results/comparative/report.md) · [Notebook](final_evaluation.ipynb)
