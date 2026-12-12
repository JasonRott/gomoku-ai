# Phase 5B 驗證

- **Frozen 輸入**。Pretrained、2,400、4,000 的 weights-only／full-resume 均重算 SHA-256，與已發佈的 Enhanced manifest 相同。另核對 `az_global_context_v1`、317,378 參數、訓練模式及累積局數。DDQN 對手核對正式 1M checkpoint。 [來源](fixed_config.json)
- **Ground Truth**。使用完整合法集合及可證明的剪枝。Bit-window solver 與獨立座標視窗 verifier 的 40 個新題正解集合逐題相同。小分支的完整棋面另以無剪枝搜尋對照。Trace 重播檢查合法棋譜、盤面雙方勝點及 parity。D4 排除覆蓋歷史固定／Value holdout、正式／Pilot 初始棋面與 Expert Dataset。Unknown 題保留搜尋診斷。 [棋例](cases.json) · [完整正解稽核](proof_audit.json)
- **搜尋與消融**。測試 64／128／256 的快照行為與獨立固定預算相同，逐項核對 action、prior、visits、Q、depth、PV、first visits、root value 及 RNG 狀態。另以真實 2,400 局 frozen 模型核對 Pure 與 Enhanced 的 64 次 snapshot。驗證 Unknown Value 歸零後仍保留 exact +1 回報，Uniform-zero 的 neural calls 確實為零。測試 Alpha-Beta node 和 time lanes 接通共用策略入口。[真實模型快照](real_model_check.log)
- **回歸**。最終以 Git 追蹤的實驗測試及 Phase 5B 專項套件執行，共 235 項通過，耗時 84.48 秒。Windows 使用 `--import-mode=importlib` 及 `MKL_THREADING_LAYER=SEQUENTIAL`，解決本機全域測試收集及 BLAS 執行環境問題。未追蹤的 Portal 和 launcher 副本不在測試範圍。C2 診斷首次遇到未造訪 edge 的空 Q，排序明確處理缺值並保留 JSON null，從 SQLite 已完成單元接續。[最終回歸紀錄](final_regression.log) · [專項測試](final_preflight.log) · [固定評估進度](fixed.log)
- **實驗稽核**。驗證 69 個固定棋面、3,105 筆 scaling 和 748 筆 ablation。獨立重播全部 238 局、4,445 手，比對開局、seed、交換先後手、落子合法性、戰術機會、終局和記錄的預算。等時間對戰逐局 batch 1，核對時間上限與實際超額欄位。直接戰術落子均為零模擬，所有對戰無 fallback。[棋譜](games.csv) · [逐手紀錄](decisions.csv) · [對戰日誌](matches.log)
- **Notebook**。以 `jason-research` kernel 執行全部 cells，讀取正式資料並呈現圖表。核心診斷供研究入口使用，這輪無 Desktop 或 Web 介面改動。[Notebook](../../search_effectiveness/search_effectiveness.ipynb)
