# Phase 7A 驗證

- **凍結模型。** 每段啟動重新核對兩個模型的 SHA-256、規則及架構 metadata。對保留的合法集合，未裁切 Q 的 stable softmax 保持排序。Value 使用完整合法集合的最大 Q，再裁切到 [−1,1]。批次結果與獨立推論用黑白互換的合成輸入核對。[設定與 SHA-256](config.json)
- **搜尋核心。** 測試 Negamax 符號、Exact Tactical Value 優先、pseudo-count 與 actual visits 隔離、浮點有效 visits 的 Q、全樹 N／W 折扣、re-root 位置／當前方／候選一致性、遊戲與 evaluator 隔離、noise 一律從無噪 prior 生成。歷史主導測試核對 R2 可推翻大量繼承的錯誤訪問，逾時測試核對實際歷史占比。特殊必要防守測試核對本來的零模擬與額外 Pre-search 的費用分開計入。[前綴診斷](reuse_prefix.csv) · [Pre-search 紀錄](forced_probe.json)
- **實驗稽核。** 核對 861 筆固定診斷、96 筆 Temperature 診斷與既有證明集合。以獨立座標掃描逐局重播 78 局強度對戰及 96 局 Self-Play，檢查 2,513 筆決策的合法性、座位、計數與實際終局，並重新計算棋譜 SHA-256。R2 完整預算的歷史比例不超過 20%。[稽核輸出](verification.json)
- **回歸。** 246 個先前測試及 10 個 Hybrid 專項測試共 **256 項通過**，耗時 53.31 秒。原始 AlphaZero、DDQN 及非 Session 搜尋的預設路徑保留。使用本機 `jason-research` 環境和 `--import-mode=importlib`。[回歸紀錄](regression.log)
