# EXP-004 Phase 4B · Rollout Policy Comparison

在 Windows 11、Intel Core i7-14700F、Python 3.12.16、NumPy 2.5.5 單程序序列執行。第一輪是 Phase 4A 的七個固定局面及五個新增戰術例，各用 seeds 404–406 和 64／256／1,024 simulations，共 324 筆。以相同 63 組 Phase 4A 設定比對，Random MCTS 的動作、根 visits 及 Q-values 全部一致。

![固定局面下的耗時、rollout 長度和戰術命中率](fixed.png)

## 第一輪 · 固定局面與 Profiling

| Simulations | Rollout | 決策時間中位數 | 實際 Rollout 平均手數的中位數 | 立即勝 | 必要防守 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 64 | Random | 0.099 s | 79.0 | 0/9 | 0/9 |
| 64 | Tactical | 0.079 s | 11.2 | 2/9 | 4/9 |
| 64 | Pattern | 0.100 s | 2.3 | 2/9 | 5/9 |
| 256 | Random | 0.419 s | 77.0 | 5/9 | 1/9 |
| 256 | Tactical | 0.597 s | 42.7 | 1/9 | 1/9 |
| 256 | Pattern | 2.253 s | 6.5 | 1/9 | 0/9 |
| 1,024 | Random | 1.710 s | 76.6 | 9/9 | 1/9 |
| 1,024 | Tactical | 2.162 s | 42.3 | 3/9 | 0/9 |
| 1,024 | Pattern | 5.768 s | 4.2 | 3/9 | 0/9 |

Rollout 長度用實際呼叫次數作分母。把 Tree traversals 算入，256 simulations 時的中位平均總長為 Random 78.8、Tactical 44.0、Pattern 8.2 手。Tactical 約少走 44%，但單手 rollout 成本中位數由 15.8 μs 升至 40.8 μs，Pattern 為 1,083 μs。以每次完成 simulation 攤分 rollout 時間，中位數分別為 1.22、1.74、8.31 ms。這些中位數分別取自同一組逐局面統計，無法直接相乘換算。

在 `quiet` 和 `edge_opening` 的 64-simulation cProfile 樣本中，Tactical 的 bit mask 勝點檢查約占總 profile 時間 35–36%，Pattern 的候選打分含棋線更新與 compound threats 約占 85–86%。Random 的 rank-based bit mask sampling 約占 28–29% 的累積時間。獨立掃描與全盤計分的 reference rollout 已逐步核對過，最佳化保持走子和 RNG 一致。[固定局面明細](fixed.csv) · [統計](fixed_summary.csv) · [cProfile](profiling.csv)

導引策略在 64 次時提高戰術命中，但在 256、1,024 次並未穩定延續。256 次時，最佳已知必要防守的 rank 中位數為 Random 30、Tactical 16、Pattern 7，已訪問的對應 Q 中位數約為 −0.50、−0.20、+0.14。Pattern 在這個預算仍是 0/9 命中。以 `direct_win`、seed 404 為例，Tactical 與 Pattern 都把兩個立即勝點估為 +1，各訪 5 次，最後選了另一個 Q 同為 +1、訪問 6 次的動作。當 rollout 容易把延後取勝也估成 +1，Visits then Q 無法辨識哪一手已證明立即取勝。

角落開局的六次 deadline probes 全部依時限停止，沒有 fallback 或 simulation cap 截斷。0.5 秒時的完成數為 Random 294、Tactical 152、Pattern 17。2 秒時分別為 1,182、668、95。這些數字是單一局面的定時探針，對局階段會改變吞吐量。[Timeout probes](timeout_probes.csv)

## 第二輪 · 配對對戰

固定先後手交換、開局與每手 RNG spawn key。主比較用 `middle` 的 256 simulations 和 0.5 秒／手，每個條件 18 局，涵蓋三個 MCTS 內部配對及各自對 Tactical、Pattern Heuristic。兩個外部策略保留既有規則和完整單步選擇，用作固定強度參照。另以 `quiet` 在 256 次重複兩個含 Tactical MCTS 的配對。`middle` 的 64 次與 2 秒／手各六局。1,024 次只跑 Random MCTS 對 Tactical MCTS 的兩局，Pattern 高預算固定局面仍完整保留，其高預算對戰因第一輪長尾成本省略。共 54 局，開局與預算各自彙總。

![Middle 開局兩種主預算的勝和敗](matches.png)

| Middle 開局，左方 W–D–L | 256 simulations | 0.5 秒／手 |
| --- | :---: | :---: |
| Pattern MCTS vs Random MCTS | 2–0–0 | 2–0–0 |
| Pattern MCTS vs Tactical MCTS | 2–0–0 | 2–0–0 |
| Tactical MCTS vs Random MCTS | 2–0–0 | 2–0–0 |
| Random MCTS vs Tactical | 0–0–2 | 2–0–0 |
| Tactical MCTS vs Tactical | 0–0–2 | 0–0–2 |
| Pattern MCTS vs Tactical | 2–0–0 | 1–0–1 |
| Random MCTS vs Pattern Heuristic | 0–0–2 | 0–0–2 |
| Tactical MCTS vs Pattern Heuristic | 0–0–2 | 0–0–2 |
| Pattern MCTS vs Pattern Heuristic | 0–0–2 | 1–0–1 |

兩種主預算對三個內部配對給出一致排序，對外部基準的結果隨預算變化。64 次時 Pattern MCTS 對另外兩組各 2–0–0，Random／Tactical 各勝一局。1,024 次的 Random／Tactical 各勝一局。2 秒下三個配對都各勝一局，六局全為黑方獲勝。`quiet` 的四局也全由黑方獲勝。這些結果是 **Pilot Evidence**，每個開局和預算最多一組交換先後手樣本。

在 0.5 秒對戰，Random、Tactical、Pattern 每手完成數中位數分別為 314、469.5、94，對應 81、80、117 筆決策。2 秒組的完成數中位數分別為 1,481、3,188.5、2,540.5，但只含各策略 6–8 筆決策，價值與耗時分布受短終局對局影響。所有 300 筆受時限控制的 MCTS 決策都達到 deadline，simulation cap 從未觸發，沒有 fallback。Wall-clock 包含 deadline 檢查間隔、棋盤還原及診斷回傳，兩組最長超出時限約 64.7 ms、23.8 ms。效率表按開局與預算分開，原始資料另保留對手及每手實際完成數。[完整棋譜](games.csv) · [WDL](wdl.csv) · [逐手成本](decisions.csv) · [效率統計](efficiency.csv)

## 後續選擇與限制

- **Phase 4C** 建議以 Tactical MCTS 作主要 rollout，保留 Random 作配對控制。Tactical 在 256 次和 0.5 秒兩種主設定對 Random 各勝兩局，單手 rollout 成本也遠低於 Pattern，適合隔離下一步加入的搜尋改動。首要驗證項目是根節點已可判定的立即勝與唯一防守，這些情況仍會被訪問次數及下游 rollout 的回報掩蓋。
- **Phase 6** 若只選一個 Phase 4B 棋力候選，先納入 Pattern MCTS，並保留 Pattern Heuristic 固定基準。Pattern 在兩個主要預算的同一開局均勝另外兩種 MCTS，但從未在本次樣本中建立對 Pattern Heuristic 的穩定優勢。Tactical MCTS 可做較低成本的對照。
- **界線**。三種 rollout 的 Q 是各自取樣策略下的平均回報，搜尋沒有為多手強制序列提供理論保證。Radius 2 本身也排除部分合法動作。每個戰術類型只由少量手工局面及 seeds 支持，對戰只涵蓋兩個開局，牆鐘結果會受硬體、快取、局面和搜尋量影響。
