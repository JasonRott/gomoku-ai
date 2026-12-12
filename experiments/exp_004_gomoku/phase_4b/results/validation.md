# Phase 4B 驗證紀錄

| 範圍 | 驗證內容 |
| --- | --- |
| 候選與戰術 | 從多個 seed 的合法棋譜抽取狀態，以原 Board 的 `wins_at` 核對雙方所有立即勝點。覆蓋黑白、邊界、水平／對角／垂直、斷四，以及己勝與被威脅同時存在。 |
| Pattern 數學一致性 | 逐候選與 Phase 3 的 make/unmake + 全盤 `estimate` 比較，核對 softmax 的正規化與 seeded sampling。再用 12 個局面逐手比較 Tactical／Pattern 的全部 rollout 落子、reward、RNG 結束狀態與棋盤回復。 |
| 成本最佳化檢查 | 另在 `quiet`、`edge_opening`、`late` 各以三個 seed 比較單條 rollout。Tactical 的 reference 用 `wins_at` 逐候選掃描，Pattern 的 reference 呼叫 Phase 3 的 `classical("Pattern", ...)`。九次配對的中位加速比各約 20.7、15.7；棋譜、reward、RNG 狀態相同。這是小樣本 wall-clock 量測。 |
| 搜尋、取消與相容性 | 檢查三個版本的根節點 parent-view reward、visits、Random 對 Version C、逾時 fallback、取消後 make/unmake 及 snapshot isolation。另將原 UCT、PUCT、帶 noise/temperature 的 PUCT 對 `911b042` 重跑 27 組 seed/position/setting，動作、非時間診斷與 RNG 狀態相同。 |
| Desktop Demo | Tkinter 實際選取兩個新策略並 Step。8 次模擬都落在 H8，visit counts 與 Q 對正式入口一致。Pause 可捨棄尚未提交的 Pattern 搜尋。 |
| Web 基線 | 本機既有 Gomoku Web 測試 16 passed、1 skipped。Phase 4B 的新策略由 Desktop 提供，Web 選單待基線同步。 |
| 回歸 | `jason-research` 下 181 項通過。回歸範圍排除本機 launch smoke 複本、獨立 Portal 環境的測試，以及會執行模型更新的 neural wrapper。 |
| 固定局面、對局及恢復 | 檢查 324 筆根統計與 histogram 一致性，逐筆比對 63 組 Phase 4A 正式 CSV。六個 time probes 均按時限停止。54 局以獨立五窗棋規逐步重播，另驗證 990 筆決策及分組 WDL。重啟 `matches` 跳過全部已完成的局，棋譜與逐手 CSV 的 SHA-256 保持相同。 |
| Notebook 與圖表 | Python (Jason Research) kernel 已完成單棋例重跑及讀取兩輪結果。固定局面與配對 WDL 的兩張圖已產生並檢視。 |

```powershell
conda run --no-capture-output -n jason-research python -m pytest -q --import-mode=importlib experiments --ignore=experiments/exp_004_gomoku/runs --ignore=experiments/exp_004_gomoku/demo/web --ignore=experiments/exp_004_gomoku/learning/test_neural.py
```
