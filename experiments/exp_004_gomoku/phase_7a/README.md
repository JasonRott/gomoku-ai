# EXP-004 Phase 7A · Frozen Hybrid Architecture Pilot

基線為 `93045e9187e03ea043a2ea41a85e8609c362fb9d`。使用 SHA-256 核對的 Enhanced DDQN 1M 與 Enhanced AlphaZero 2,400。DDQN 以完整合法 Q 的最大值裁切至 [−1,1] 作 Value，以實際候選的原始 Q 除以 τ 做穩定 Softmax。DDQN-P 混用 AZ Value，DDQN-P0 將未知非終局 Value 設為零。DDQN-PVQ 的 Q 為 `(clip(Q_D)+W)/(1+N)`。一個 pseudo-count 只進 Q，從探索計數、實際 visits 與 policy 統計排除。PUCT 的 c=1.5，Radius 2，真實終局與 Exact Tactical Value 優先，Negamax 按層反號。

## 實驗設計

- **7A.1** 重用 Phase 5B 的 35 個有完整正解集合的棋例、三個 Unknown，以及 Phase 5 歷史稽核另有證明的三個必敗局面。四個預算取同樹快照。Root Value MSE 只以 27 個必勝加三個必敗作分母。八個唯一短期防守棋面有動作正解，上述防守成立不保證局面 Value。以 512／1,024／2,048 正解數、平均 neural evaluations 選兩個 DDQN 版本。τ 敏感度使用六個有解及兩個 Unknown 的子集，完整對戰固定 τ=0.2。
- **7A.2** 128／1,024 次使用集中及分散兩個開局。0.1／1 秒使用共同分散開局，batch 1 並以實際決策耗時衡量，Raw DDQN 直接決策。每格交換先後手，各預算分開計勝率。模型配對後，依對 Raw DDQN 的成績、全部配對成績選 Reuse 代表。分散開局的 1 秒組缺少實際重用機會後，用集中開局加測 R0／R1／R2，也在相同開局補一組 2,048 次代表配對。
- **7A.3** R0 為 Fresh Tree，R1 保留沿實際落子到達的 subtree。R2 以同一係數 `min(1,0.25·B/N_old)` 乘遍歷樹的有效 N、W，保留 base prior、Q seed 與 exact results。父探索計數是本節點 outgoing weights 之和。有效統計保留浮點數，另以整數逐筆累計本次 root visits。實際完成 B 手模擬後，繼承分量占比最多為 0.25B/(B+0.25B)=20%。1 秒組使用名義 B=1,024 計算折扣，實際搜尋按 deadline 截停，另保存最終歷史占比。輸出也保留 fresh-only action。Session 只屬一局和一個凍結 evaluator，實際落子不在已探索子樹時讓下一手重建。啟用 noise 時只以未混合 prior 重新生成。本輪所有正式對戰關閉 noise、temperature 及 Pattern Guidance。
- **7A.4** 同 frozen 版本自我對弈，兩個座位在同一局共用持久樹。Batch 20 以 20 組共同開局和 seeds 啟動，Batch 1 取同清單前四組。執行 512／1,024、R0／入選 Reuse。根據完整局數及實際 elapsed 推估四／八小時純資料生成量。估算不包含 optimizer、replay、checkpoint 或正式 evaluation，也會受未來訓練的取樣規格影響。

固定題時間含跨局 GPU 排程。固定模擬數的對戰整批進行，批次大小隨剩餘棋局改變。比較真實單手延遲使用等時間組與 throughput 的 batch 1。樹記憶體以已配置 NumPy arrays 的 payload、節點及邊數描述。GPU peak 記錄 PyTorch allocated bytes。

## 重跑

```powershell
$W = 'tmp/exp004_phase7a'
$M = 'experiments.exp_004_gomoku.phase_7a'
conda run --no-capture-output -n jason-research python -m "$M.pilot" --output $W
conda run --no-capture-output -n jason-research python -m "$M.pilot" --output $W --supplement-only
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
conda run -n jason-research python -m "$M.report" --work $W --output experiments/exp_004_gomoku/phase_7a/results
```

固定診斷、個別對局、完整 throughput cells 寫入 SQLite；相同配置可接續。若分開執行，可以先以 `--fixed-only` 產生固定資料，再用原指令繼續同一目錄。模型只作凍結推論。此入口不執行正式訓練。

[Pilot 報告](results/report.md)
