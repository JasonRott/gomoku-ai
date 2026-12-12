# Phase 5 Final 與 Phase 6 驗證

- **歷史資料**。正式訓練 archive 的 SHA-256 與已發布壓縮檔解壓後相同。九個生成模型與該輪 Replay 均通過 checkpoint manifest 檢查。核對 60 個原始 Policy 向量、360 筆比較列、六個 Exact Value Target 記錄及全部 12 局反事實續演。128 重建的所有分布與原始向量相同。[稽核設定](../../../phase_5/results/historical_audit/config.json) · [Phase 5 報告](../../../phase_5/results/historical_audit/report.md)
- **核心**。測試 Neural AB-P／PV 的 ±WIN、唯一防守、Negamax Value 符號、內部精確回報、原棋面隔離和成對座位。原 Classical Alpha-Beta、PUCT 及既有 MCTS 保持原預設設定。追蹤的實驗回歸及兩個專項套件共 **246 項通過**，耗時 50.52 秒。Windows 報告與回歸使用 MKL SEQUENTIAL，排除本機不同 OpenMP runtime 的初始化衝突。[回歸紀錄](regression.log)
- **對戰與戰術題**。逐局重播全部 528 個完整棋譜。對有逐手原始資料的 4,682 手，核對行動者、座位、合法落子、終局、預算與有記載的戰術欄位。核對全部 350 筆 Neural AB 固定題的合法動作與 Phase 5B 獨立證明正解。歷史來源和新增條件均可由設定檔追溯。[設定與 SHA-256](config.json)
- **Notebook**。以 Python (Jason Research) kernel 成功執行全部 cells。獨立讀取最終稽核及對戰 CSV，呈現圖表。新增搜尋入口為核心 policy adapter，這輪未新增 Desktop 或 Web 設定。[Notebook](../../final_evaluation.ipynb)
