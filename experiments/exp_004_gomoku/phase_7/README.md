# EXP-004 Phase 7 · Search-enhanced DDQN Training

基線為 Phase 7A commit `52d27f37d64d03a4913f5f944de40a46e04e83b9`。正式流程從已核對的 Enhanced DDQN 1M 載入 Online 與 Target，同時配置獨立的 Adam 和空 Replay。網路沿用 64 channels、四個 residual blocks 與 Global Average／Max Context，輸出單一 225 維 Q 向量。Frozen DDQN 與 Enhanced AZ 2,400 的權重 SHA-256 保存在每項正式設定。

正式權重的里程碑篩選、Holdout 對戰與搜尋預算比較見 [Phase 7B Final Model Evaluation](../phase_7b/results/report.md)。

## 搜尋與目標

每輪 20 局完成後才更新 Online Network。各局獨立使用 Fresh Tree，跨局 batch 20。以未裁切的 Q 建立 Radius 2 內的 `softmax(Q/0.2)` prior，使用 512 simulations、c=1.5、Root／All-tree Exact Tactical Filtering 及 Negamax mean backup。未證明的 leaf 估值為零，真正終局與已證明局部戰術值優先。保留每手訓練搜尋的 noise 前 prior。一般根加入 α=0.03、權重 0.25 的 Dirichlet noise。絕對第 1–20 手按 visits 抽樣，之後 Max Visits 和均勻平手選擇，直接戰術決策優先。

令 `a* = argmax_{a∈Legal(s')} Q_online(s',a)`。非終局 TD target 為 `clip(−Q_target(s',a*),−1,1)`，終局採落子方實際回報。TD Huber loss 與有效 Policy Cross-Entropy 以 `L = L_TD + 0.1 L_policy` 合併。一般 P0 搜尋需至少一個非零真實終局或精確戰術回報才蒸餾，同一 Radius 2 候選集合上的目標為 normalized visits。立即勝以全部勝點的均勻分布蒸餾，唯一防守以 one-hot 蒸餾，兩種都在**完整合法集合**上計算，保留可學梯度。已證明必敗與未達 Evidence Gate 的局面只用 TD。外部對手一般動作只用 TD，完全相同的確切立即勝／唯一防守可提供 exact policy target。Gate 是資料篩選條件。備份 Q 與零 leaf 值沒有直接回傳給 TD learner。

Adam lr=1e−4，batch 256，Replay 200,000。跨 warm-up 5,000 時只為超出的新增 transitions 記額度。每四筆符合資格的新增資料更新一次，整數餘額跨輪保留。Target 每 1,000 次更新同步。D4 同步轉換當前棋盤、action、下一棋盤、候選集合與 policy target。

## 對手、初始棋盤與可靠性

各局隨機指定 learner 顏色。50% Current P0、20% Frozen DDQN、15% 最近六個 Phase 7 里程碑（空池用 Frozen DDQN）、10% AZ-2400 Enhanced PUCT-128、2.5% Pattern、2.5% Alpha-Beta 500 nodes。非搜尋型 Frozen／Historical DDQN 在一般局面有 5% 合法隨機探索。前半段按 Empty／Concentrated／Distributed 40／30／30%，後半 70／15／15%。以 run 首次指定的目標時長決定半程，延長沿用原後半分布。非空前綴 6–12 手，排除正式評估來源與 D4 等價盤，前綴不入 Replay。

每約 5 秒寫 `status.json` 與 console。每 5 分鐘的首個安全輪次邊界輪替 A/B Recovery，每 30 分鐘保存獨立 checkpoint，正常結束與安全停止也保存 latest。Checkpoint、必要紀錄、資料生成及 optimizer 計入有效時間。程序以安全輪次為停止單位，可能略超目標時長。Ctrl+C 或 STOP 會放棄尚未完成的資料生成輪並還原其 RNG。已開始的 optimizer 輪則完整結束。硬中斷時從最近完整且 SHA-256 有效的 checkpoint 接續，將超出其轉移數的日誌移至 interrupted JSONL。每個 run 使用檔案鎖。發現非有限 Q、Loss 或梯度立即以錯誤退出。

## 啟動、停止與恢復

在 repo root 執行。預設的正式 run 為 `tmp/exp004_phase7/formal`，所有模型、Replay 與棋譜保存在本機。

```powershell
$Phase7 = 'experiments/exp_004_gomoku/phase_7/run_formal.ps1'
& $Phase7 -Hours 8
Get-Content 'tmp/exp004_phase7/formal/status.json'
& $Phase7 -Stop
```

背景執行優先以 `-Stop` 建立 cooperative STOP marker。等舊程序退出後移除 marker，再以相同命令恢復。延長至累積 12 小時使用 `-Hours 12`，保留原 curriculum 分界。正式設定核對 run 及 checkpoint 中記錄的原始模型與設定，拒絕續接 Smoke 資料。

```powershell
Remove-Item -LiteralPath 'tmp/exp004_phase7/formal/STOP' -ErrorAction SilentlyContinue
& 'experiments/exp_004_gomoku/phase_7/run_formal.ps1' -Hours 8
```

每次啟動的 `attempts/<id>` 保存 stdout、stderr、launcher log 與退出狀態。正式目錄的 `games.jsonl` 保存棋譜、開局、雙方 actor、seed、Policy source 和每手搜尋量。 `training.jsonl` 保存有效時間、資料多樣性、著法證據比例、輸出範圍、梯度、兩項 loss、CPU／GPU 成本、Replay 與版本。

[Preflight 驗證](validation.md)

正式 8 小時訓練已完成，最終 checkpoint 及完整逐局紀錄保存在本機。[正式結果、SHA-256 與獨立稽核](results/formal/report.md)
