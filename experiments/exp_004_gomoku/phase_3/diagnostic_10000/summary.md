# EXP-004 Phase 3 · Frozen DDQN 診斷

直接讀取正式訓練的七個 weights-only checkpoints。每個 checkpoint 對三種既有對手各跑 30 局。Seed 4306 產生 15 個合法六手開局，每個開局交換先後手，policy RNG 依開局、對手與角色分流。各 checkpoint 使用同一批開局與 seeds。DDQN 設 ε=0，平手隨機。Pattern Heuristic 依固定候選及評分跑完一層，無 wall-clock 截斷。[逐局數表](games.csv) · [分角色摘要](match_summary.csv) · [設定與模型 SHA-256](config.json)

| Checkpoint | 對 Random 勝／和／負 | 對 Tactical 勝／和／負 | 對 Pattern Heuristic 勝／和／負 | 戰術命中 |
| ---: | --- | --- | --- | ---: |
| 0 | 28／0／2 | 0／0／30 | 0／0／30 | 0／40 |
| 100 | 30／0／0 | 5／0／25 | 0／0／30 | 20／40 |
| 500 | 30／0／0 | 9／0／21 | 0／0／30 | 17／40 |
| 1,000 | 30／0／0 | 6／0／24 | 0／0／30 | 9／40 |
| 2,000 | 30／0／0 | 7／0／23 | 0／0／30 | 20／40 |
| 5,000 | 30／0／0 | 15／0／15 | 1／0／29 | 32／40 |
| 10,000 | 30／0／0 | 25／0／5 | 0／0／30 | 32／40 |

每類戰術題只有一個基礎棋例及八種 D4 變換。正解來自獨立視窗枚舉。立即成五找所有可補成五的格；唯一必要防守找對手唯一成五點且己方無立即勝。直四題找能造出兩端開放的連續四，跳四題找包含一個內部空格的四子五格窗，活三題找能再一步形成兩端開放直四的三。排名採 competition rank，平手同名次。逐題列合法 Q 的平均、標準差、分位數、最小最大、各正確動作的排名與 Q。這些對稱題並非獨立棋局。[逐題數表](tactical.csv) · [按棋型摘要](tactical_summary.csv)

立即成五自第 500 局起 8/8，直四、跳四與活三在第 5,000／10,000 局各 8/8。唯一必要防守在七個 checkpoints 都是 0/8。第 10,000 局正確防守格的排名中位數為 86.5，平均 Q −0.9887，平均最高合法 Q −0.4433。八個棋面都選錯，若對手採取立即勝，實際回報必為 −1。模型把這些可被立即擊敗的動作排在防守格前面。全 40 題合法 Q 範圍 [−1.1799, 1.0822]，11.49% 超出 [−1,1]，其中防守題為 55.93%。這是固定棋例的診斷，範圍比例不代表整個對局分布。

訓練局長由前 100 局平均 108.6 手降到最後 5,000 局平均 23.33 手。各區間 Loss 按實際更新數加權，501–1,000 局約 0.0403，最後 5,000 局約 0.0225。Epsilon 依紀錄的累計 transitions 與原排程重建，最後一局結束後的值為 0.3661。這與局長和 TD loss 一樣，反映訓練資料及預算。[完整訓練趨勢](training.csv) · [分段摘要](training_summary.csv)

從 repo root 重跑時請指定全新輸出目錄。

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_3.diagnostics --device cuda --source experiments/exp_004_gomoku/runs/formal/ddqn --output experiments/exp_004_gomoku/phase_3/diagnostic_replay
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_3.summarize_diagnostics experiments/exp_004_gomoku/phase_3/diagnostic_replay
```
