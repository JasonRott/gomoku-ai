# EXP-004 Phase 5 · Enhanced AlphaZero

Enhanced 保留 317,378 參數的 `az_global_context_v1`。自 seed 7861 獨立初始化，使用 10,000 個 expert 棋面做 500 次 Policy-only Adam 更新。另有 600 個不重複驗證棋面。Policy teacher 來源各半，Enhanced DDQN 1M 的 Q-score softmax 使用 τ=0.20，Pattern score 使用原 Phase 3 的 τ=50。兩者各自正規化。DDQN 的 Q 值以終局回報尺度訓練，因此使用小於一個 reward 單位的溫度，使合理動作保有相對偏好及非零權重。實際一般棋面的平均 target entropy 為 DDQN 3.65、Pattern 2.45 nats。立即勝和唯一防守使用精確 target。

## 訓練規則

- Root 和新展開的子節點先用完整合法棋格做 bit-mask 戰術判定。立即勝的 policy 在所有勝點均勻分配，精確 value 為 +1。唯一防守是 one-hot，value 為真實終局回報。多威脅的 policy loss mask 為 false，value 為 −1。所有遊戲走到棋規認定的終局。
- 一般 Root 或 child expansion 使用 Radius 2，空盤 H8。Neural priors 在候選集合上重新正規化。Policy CE 使用完整合法棋格上的 masked softmax。對有效 target 取平均，整個 batch 都無有效 target 時 CE 為 0。
- 搜尋每手建新樹、PUCT c=1.5、128 次模擬、Negamax Mean Return Backup。子節點的立即勝與多威脅精確回報直接反號備份。唯一防守 singleton 在初訪當次即沿邊走下去。Root 直接戰術決策使用零次 simulations。
- 一般訓練 Root 的 prior 為 `(1−β) p_network + β p_pattern`，β 在每局開始固定為 `0.5×max(0,1−g/2400)`。混合後才加 Dirichlet noise（α=0.03、權重 0.25），僅棋盤絶對前 20 手採 Visit-count sampling。β=0 時跳過 Pattern 計算。評估關閉指導、noise 和 sampling。
- 以 Expert Pretrained weights、fresh Adam（lr=1e-4）、空 FIFO（10,000）與獨立 RNG 開始。一輪 20 局用同一凍結模型與跨局 batch 20。Warm-up 2,048，batch 256，replay ratio 8，保留 update credit 的餘數，D4 augmentation，L2=1e-4。四千局的 Empty／General／Tactical 權重分別為 1–1,200 局 30／40／30%，1,201–2,400 局 60／25／15%，2,401–4,000 局 80／10／10%。初始 prefix 僅建立棋盤。

## 重跑與恢復

```powershell
$Root = 'tmp/exp004_phase5/enhanced_az'
$Phase = 'experiments/exp_004_gomoku/phase_5'
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.enhanced.expert --output "$Root/expert"
& "$Phase/run_formal.ps1" -Output "$Root/pilot" -Games 80 -Pilot -EnhancedPretrained "$Root/expert/pretrained.model.pt"
& "$Phase/run_formal.ps1" -Output "$Root/pilot" -Games 180 -Pilot -EnhancedPretrained "$Root/expert/pretrained.model.pt" -Resume
& "$Phase/run_formal.ps1" -Output "$Root/formal" -Games 4000 -EnhancedPretrained "$Root/expert/pretrained.model.pt"
```

續跑正式軌跡時使用相同參數，並加 `-Resume`。每 20 局寫入 A/B 與 milestone。Ctrl+C 依原輪次交易規則停止。原 checkpoint、Teacher weights、expert 目標陣列與 full-resume 留在本機。

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.enhanced.audit --run "$Root/formal" --games 4000
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.enhanced.evaluate --run "$Root/formal" --expert "$Root/expert" --output "$Root/evaluation" --original-1000 tmp/exp004_phase5/formal_1000 --original-4000 tmp/exp004_phase5/formal_4000
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_5.enhanced.report --run "$Root/formal" --expert "$Root/expert" --pilot "$Root/pilot" --evaluation "$Root/evaluation" --output "$Phase/results/enhanced"
```

## 評估與 Demo

固定棋例、Value holdout、開局及 seeds 直接沿用 Original。Raw Neural Policy 與 Pure PUCT 保留完整合法動作，用於評估網路本身。Enhanced PUCT 的立即勝防命中主要檢查規則與搜尋整合。每個 Pretrained／1,000／2,400／4,000 局模型的 Enhanced 模式對七個代表基準，在三個開局交換先後手。額外以純搜尋及 raw 做代表配對，並以 0.25 秒每手比較最終 Enhanced 與 Original 4,000 局、C2。在 Desktop 四個 neural 相關策略中，**Neural Policy** 即 Raw，**AlphaZero-style** 即 Pure PUCT，另可選 **Enhanced PUCT**。三者共用同一 **AZ model** 欄。

[研究報告](../results/enhanced/summary.md) · [驗證紀錄](../results/enhanced/validation.md) · [Notebook](enhanced.ipynb)
