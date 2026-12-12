# Phase 5 驗證

| 項目 | 結果 |
| --- | --- |
| Network 與 checkpoint | 2×15×15 輸入、225 logits、Tanh scalar、317,378 parameters。Weights-only loader 驗證沒有 architecture 欄位的 Original AZ／DDQN，以及 Enhanced DDQN 和新 AZ。 |
| PUCT 與 targets | 完整合法 priors、正規化 visit counts、逐層 Negamax、真實終局和 D4 映射。合成 evaluator 的舊、新 sequential PUCT 在 noise／temperature 設定下動作、visits、Q、RNG 一致。用最終 frozen GPU checkpoint 的四個棋例對照原 single-board PUCT，動作、visits、Q、priors 完全一致。 |
| CUDA batch | Batch 1／8／16／20 分別重跑同 seed 兩次，各自重現。相對 Batch 1，最大 prior 絕對差約 1.01×10⁻⁶，最大 value 差約 5.40×10⁻⁶。跨 batch shape 不要求相同棋譜。 |
| Curriculum 與 replay | 驗證 A／B／C 邊界與分布、棋譜前綴合法、D4 holdout 排除、絕對手數 temperature、FIFO 淘汰、跨 warm-up credit 及小數延續。100 個實際起始前綴逐一重建並確認非空局面不在本次評估 holdout。 |
| Recovery | 人工中斷第二輪，保存、恢復、重跑後，optimizer、model、replay、RNG 與計數和不中斷執行一致。真實 Pilot 由 80 局 A/B／latest 驗證後延長至 100，所有 milestone 的 weights 與 resume SHA-256 核對通過。 |
| 評估與報告 | 100 局 self-play、10 局評估棋譜逐局獨立重播。36 個 frozen searches 核對完整 visits、合法 priors 和正規化。經 Python (Jason Research) kernel 執行 Notebook，learning curves 已檢視。 |
| Desktop／Web | Tkinter 由實際座位選項載入新版 weights，Raw Policy 和 PUCT 動作與核心一致。Web 既有基線 16 passed、1 skipped，新版選項待 Portal 同步。 |
| 回歸 | 226 項 pytest 通過，包含以 subprocess 隔離的六項 Phase 5 核心檢查。Windows 原生 OpenMP 在單一程序混載時會衝突，測試採既有的 PyTorch 子程序隔離方式。保留 Phase 4 的 UCT／PUCT 入口、既有正式結果與 checkpoint。 |

```powershell
conda run --no-capture-output -n jason-research python -m pytest -q --import-mode=importlib experiments --ignore=experiments/exp_004_gomoku/runs --ignore=experiments/exp_004_gomoku/demo/web --ignore=experiments/exp_004_gomoku/learning/test_neural.py
```

最後一個模型與恢復檔保存在本機 `tmp/exp004_phase5/pilot/latest.model.pt`、`latest.resume.pt`，連同 milestones 和 A/B slots 一併保留。Git 僅保存小型設定、日誌與評估產物。
