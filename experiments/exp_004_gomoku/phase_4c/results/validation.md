# Phase 4C 驗證紀錄

| 檢查 | 驗證範圍 |
| --- | --- |
| 完整勝點與 Radius 2 | 17 個固定局面的雙方勝點以完整合法集合的 ray-counting 及獨立五視窗掃描交叉比對。涵蓋黑白、交叉威脅、邊界、不同方向及斷四。所有勝點都位於 Radius 2。 |
| Root 及 In-tree | 多個勝點採 seeded uniform。優先立即勝，再處理唯一防守和對手多勝點。第一次走訪必走唯一防守。確定性 leaf 可重複使用，首次分類只計一次，Board 仍為進行中。 |
| Backup、還原與預算 | 核對確定性 +1 及 −1 的 parent-view backup、實際 terminal 與確定 leaf 計數、訪問數、無 rollout 覆蓋、make/unmake、hash、取消及 timeout/fallback。 |
| Desktop | Tkinter 實際座位入口搭配 Step 啟動。在立即勝、唯一防守與多威脅棋面，落子與核心 C2 一致且狀態列顯示原因。另驗證空盤 H8、一般 simulations 與 Pause。 |
| 本機 Web 基線 | 現有 Portal 的 Gomoku 測試 16 passed、1 skipped。Phase 4C 新入口在 Desktop 驗收，Web 選單待 Portal 基線同步。 |
| 固定局面 | 1,041 筆決策、12 筆時限探針。C0／R0 與 Phase 4B 正式 CSV 的 216 筆共同決策逐一核對落子、根 visits 和 Q。安靜根的 C1／R1 亦與各自 baseline 逐筆一致。 |
| 對戰與恢復 | 68 局逐局獨立重播，核對 968 筆逐手戰術標籤、每局終局與分組 WDL。恢復執行跳過已完成對局，重新匯出的棋譜、逐手 CSV 和 WDL 的 SHA-256 完全一致。 |
| Notebook 與圖表 | 使用 Python (Jason Research) kernel 完成棋例重跑、配對 Q 誤差及 WDL 讀取。已檢視固定局面和 WDL 圖。 |
| 舊版回歸 | 225 項通過。原 UCT、PUCT、PUCT noise/temperature 另與 `911b042` 比對 27 組動作、非時間診斷及 RNG 結束狀態。回歸範圍排除本機複本、獨立 Web 環境及會執行模型更新的 neural wrapper。 |

```powershell
conda run --no-capture-output -n jason-research python -m pytest -q --import-mode=importlib experiments --ignore=experiments/exp_004_gomoku/runs --ignore=experiments/exp_004_gomoku/demo/web --ignore=experiments/exp_004_gomoku/learning/test_neural.py
```
