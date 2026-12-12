# Phase 2 驗證

固定棋例涵蓋長連、各種四與三、活二、三種複合威脅、重疊與假活三。棋型以能實際成五或延伸出活四的格子判定。複合 bonus 取不同威脅且無共同單點防守的情況，作為靜態評分。完整 Negamax 和 Alpha-Beta 在小局面及同一深度得到相同值，另測 TT 命中、關閉 TT、預算中止及棋盤回復。候選縮減屬於 heuristic，分數達到 terminal 級時也只表示本次搜尋樹的回傳值。

[正式數表](search.csv) 固定三個 15×15 局面與兩個 node budgets。100 nodes pilot 成功後使用原定 1,000、10,000 nodes。Quiet 局面由深度 2 增至 4，執行約 0.145、1.360 秒，10k 中 7,423 個 leaf evaluations 和 571 次 TT hits。Middle 局面在 10k 預算下，於深度 3、3,115 nodes 提前停止。Direct-win 的兩個預算皆耗 3 nodes。本機 wall time 隨 CPU、快取及候選分支變動，並非固定承諾。大量節點需對雙方掃描局部視窗並彙總棋型，是主要成本。

[設定與局面](config.json) 記錄整份 benchmark。從 repo root 執行 `conda run -n jason-research python -m experiments.exp_004_gomoku.phase_2.benchmark`。
