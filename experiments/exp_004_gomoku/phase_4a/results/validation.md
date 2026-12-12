# Phase 4A 驗證

| 檢查 | 結果 |
| --- | --- |
| 三種設定 | 完成 189 筆固定局面決策，每筆皆用完指定 simulations，所有落子合法。B／C 的 63 組配對搜尋表逐一相同。 |
| 候選與規則 | 驗證 H8、角落、相隔棋子鄰域、完整合法集合及 make/unmake。獨立掃描逐手核對 Radius 2 rollout 的候選及 seeded uniform rank。含勝點及唯一防守的棋面仍有其他候選。 |
| Backup 與預算 | 一手立即勝的父節點 Q 為 +1，兩層受控樣本核對負號。根 visits、depth 與 rollout histogram 頻數配合完成模擬數。測試涵蓋時限、取消、零完成 fallback 與 snapshot 隔離。 |
| 回歸 | `jason-research` 下 140 項測試通過。另與 `911b042` 的 engine 配對 27 次，原 UCT、PUCT 及 PUCT noise/temperature 的動作、非時間診斷、RNG 結束狀態均一致。重新訓練類的 neural 測試未執行。 |
| Desktop smoke test | Tkinter 實際透過座位選單切換原 UCT 與 Phase 4A。空盤 Step 用 C 執行 8 simulations，H8 的 visit count 與 Q 符合正式 adapter。原 UCT 保有 225 個根候選，Pause 可丟棄背景工作。 |
| 本機 Web baseline | 現有 Portal 的 Gomoku 測試 16 通過、1 跳過。Phase 4A 新策略入口在版本控制內的 Desktop Demo。 |
| Notebook | 以 Python (Jason Research) kernel 執行三個版本的單一局面及存檔彙總。 |
| 執行恢復 | 強制第二場測試對局拋錯，確認 traceback 記錄、第一局持久化、重啟只執行第二局。實際 Pilot 完成六局，逐局重播並用獨立 full scan 核對終局。 |

回歸指令（Repository 根目錄）

```powershell
conda run --no-capture-output -n jason-research python -m pytest -q --import-mode=importlib experiments --ignore=experiments/exp_004_gomoku/runs --ignore=experiments/exp_004_gomoku/demo/web --ignore=experiments/exp_004_gomoku/learning/test_neural.py
```

[研究摘要](summary.md) · [設定](config.json) · [固定局面 CSV](pilot.csv) · [對戰 CSV](games.csv)
