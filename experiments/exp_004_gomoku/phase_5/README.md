# EXP-004 Phase 5 · Global-context AlphaZero

- [1,000 局正式訓練設定與重跑方式](Formal_1000.md) · [正式研究報告](results/formal_1000/summary.md) · [驗證紀錄](results/formal_1000/validation.md)
- [正式 Learning Progress Notebook](formal_1000.ipynb)
- [4,000 局續訓規格與重跑方式](Formal_4000.md) · [0–4,000 局研究報告](results/formal_4000/summary.md) · [Notebook](formal_4000.ipynb)
- [Enhanced AlphaZero 訓練與評估指南](enhanced/README.md) · [研究報告](results/enhanced/summary.md) · [Notebook](enhanced/enhanced.ipynb)
- [Phase 5B Search Effectiveness 設定與重跑](search_effectiveness/README.md) · [研究報告](results/search_effectiveness/summary.md) · [Notebook](search_effectiveness/search_effectiveness.ipynb)
- **Phase 5 正式研究已結案。** 歷史稽核從原始 Replay 恢復 60 個 Policy／Value Target，並以四個搜尋預算和完整配對續演驗證。Phase 5B.3 高預算控制訓練為 Deferred。[最終稽核](results/historical_audit/report.md) · [Phase 6](../phase_6/README.md)

## 100 局 Pilot

研究基線為 `91bb2973897c91657f9547817b9021a57ab26c07`。[成果與成本推估](results/context_pilot/summary.md) · [驗證](results/context_pilot/validation.md) · [Notebook](context_pilot.ipynb)

## 模型與目標

| 區段 | 設定 | 參數 |
| --- | --- | ---: |
| Backbone | 2×15×15（當前方／對手），3×3 Conv + ReLU，64 channels，4 個 residual blocks，每個含兩個 3×3 Conv | 296,640 |
| Policy | 將逐格特徵與全局 average／max 廣播後串接，1×1 Conv 192→64 → ReLU → 1×1 Conv 64→1，展平成 225 logits | 12,417 |
| Value | 全局 average／max 串接，Linear 128→64 → ReLU → Linear 64→1 → Tanh | 8,321 |
| 合計 | `az_global_context_v1`，獨立初始化 seed 5504 | **317,378** |

Policy 在所有合法格上 masked softmax。每手重新建立完整合法動作的 PUCT tree，$c=1.5$，leaf 用神經策略與價值，備份每層反號，$\gamma=1$。訓練策略目標為 $N(s,a)/\sum_b N(s,b)$，價值目標為最終贏家乘該樣本的當前玩家。每輪同一個 frozen network 走完 20 局，再以 Adam、learning rate $10^{-4}$ 更新。損失是 masked cross-entropy、value MSE 及 $10^{-4}\sum_j \theta_j^2$。

Root noise 為 Dirichlet α=0.03、權重 0.25。盤面絕對手數小於 20 時依 visit 分布選動作，第 21 手起使用 Max Visits 及 seeded uniform tie。初始棋譜手數納入這個判定。Policy target 在所有回合保留完整 visit 分布。評估關閉 noise 和 temperature sampling。正式訓練和 Desktop 的新版策略共用逐樹 PUCT，舊架構依 checkpoint metadata 載入各自相容的頭。

## 初始狀態與 Replay

Formal curriculum 依累積 game index 將前 30%、中間 30%、最後 40% 分為 A／B／C。Empty／General／Tactical 機率分別為 30／40／30%、60／30／10%、100／0／0%。Pilot 固定 Stage A。General 由 Random、Tactical 與 Pattern Heuristic 產生合法前綴。Tactical 以方向、顏色、位置及攻防三連／斷四／四連生成，使用獨立狀態 RNG。已發佈的 Phase 4C 非空固定局面與其 D4 等價類均排除，也是本次 Phase 5 的固定與配對評估來源。空棋盤是指定的訓練初始狀態與成本探針。前綴只重建合法棋面，從之後的 AlphaZero 決策才建立訓練樣本。

FIFO replay 容量 10,000，warm-up 2,048，uniform sample 256 positions，每樣本獨立 D4 augmentation。每輪以 $M$ 表示當輪越過 warm-up 後新增的 positions，更新額度增加 $8M/256$，執行整數部分並保留餘數。暖身存量仍可被 replay 抽到。版本、stage、family 與邏輯入列順序隨 replay 存入 resume。Age 是該筆入列後新增的 positions 數。Opening、對局落子、搜尋、Replay 抽樣及 D4 各用獨立 RNG stream。

## 重跑與恢復

從 Repository 根目錄執行。先跑 Profiling 再決定 batch 與 simulations。

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.profiling --output tmp/exp004_phase5/profile
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.training --output tmp/exp004_phase5/pilot --games 80 --simulations 128 --inference-batch 20
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.training --output tmp/exp004_phase5/pilot --games 100 --simulations 128 --inference-batch 20 --resume
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.evaluate_pilot --run tmp/exp004_phase5/pilot --output tmp/exp004_phase5/evaluation --simulations 128
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.profiling --output tmp/exp004_phase5/repeat_profile
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_5.report_pilot --run tmp/exp004_phase5/pilot --profile tmp/exp004_phase5/repeat_profile --selection-profile tmp/exp004_phase5/profile --evaluation tmp/exp004_phase5/evaluation --output experiments/exp_004_gomoku/phase_5/results/context_pilot
```

遊戲和 optimizer updates 都以完整 round 為提交邊界。Ctrl+C 若發生在 self-play，捨棄未完成輪並復原該輪開始時的 RNG，續訓會從同一組開局重跑。若已進入 gradient updates，完成該輪才保存。檔案鎖阻止同輸出目錄的重複寫入。交替 A/B recovery、每輪 transition milestone、latest 的 weights-only／full-resume 均保留本機，並驗證 SHA-256。完整 stdout／stderr 在每次啟動的 attempts 資料夾。模型及 optimizer/replay binaries 留在 Git 排除的本機目錄。Formal 入口需另行指定 `--formal --formal-budget N --games N`，維持獨立的輸出目錄。

**Desktop** 可用新版 `.model.pt` 選取 Neural Policy 或 AlphaZero-style，沿用現有預算、診斷與 worker。**Web** 策略入口待 Portal 基線同步。
