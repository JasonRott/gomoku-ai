# Phase 6 Pilot

九種策略共 36 個配對，每個配對以同一合法開局交換先後手，共 72 局、360 次決策。Pilot 開局預下 220 子，模型使用兩局 DDQN 與兩局 AZ 的 frozen checkpoints。搜尋時間上限 25 ms，MCTS simulations 上限 4，seed 406。這組近終局資料只驗證評估、色方交換、落子、計量與 rating 擬合，不能用來選擇正式 AI。

[W/D/L](wdl.csv) 按先後手報告，[個別決策](decisions.csv) 分列 time、inference、nodes、simulations，[tactics.csv](tactics.csv) 記兩個直接勝／防手的結果，[elo.csv](elo.csv) 為固定對手池的相對擬合。模型權重的來源、訓練計數及開局序列見 [config.json](config.json)。Pilot 中 UCT 平均約 0.29 ms，AlphaZero-style 4.07 ms，Neural Alpha-Beta 16.93 ms。近終局小分支與 4-simulation 上限限制了這些數值的外推。

Tkinter 測試從實際模型檔載入 DDQN 和 AZ，兩座位分別完成一步並呈現 Q 及 visit counts。Phase 1–2 原有 benchmark 檔保留，Classical Alpha-Beta 使用原有預設分支。
