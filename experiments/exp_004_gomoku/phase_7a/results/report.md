# EXP-004 Phase 7A · Hybrid Architecture Pilot

## DDQN–MCTS 整合

使用 Enhanced DDQN 1M 與 Enhanced AlphaZero 2,400 凍結模型。所有搜尋採 Radius 2、Root／All-tree Exact Tactical Filtering、c=1.5 與 Negamax。固定題採同樹快照。35 題有動作正解，另有三個 Unknown 及三個歷史已證明必敗局面。[公式與重跑方式](../README.md) · [模型 SHA-256 與設定](config.json)

| 策略 | 128 | 512 | 1,024 | 2,048 | 1,024 時正解質量 | 1,024 時 Root Value MSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw DDQN | 24／35 | — | — | — | 10.7% | 0.02214（Raw） |
| AZ-PV | 35／35 | 35／35 | 35／35 | 35／35 | 92.5% | 0.00031 |
| DDQN-P | 20／35 | 20／35 | 20／35 | 20／35 | 55.1% | 0.00124 |
| DDQN-PV | 20／35 | 19／35 | 18／35 | 20／35 | 53.3% | 0.00329 |
| DDQN-P0 | 21／35 | 29／35 | 30／35 | 32／35 | 41.4% | 0.50086 |
| DDQN-PVQ | 26／35 | 23／35 | 20／35 | 23／35 | 38.9% | 0.00252 |

DDQN-P0 是固定題的最佳 DDQN 混合版本。它在 1,024 次修正 Raw 錯題 9 題，另有 3 題 regression。2,048 次為 10 修正、2 regression。DDQN-PVQ 在 128 次命中 26 題，較高預算的 regression 增加，1,024 次為 10 修正、14 regression。替換成 AZ 或 DDQN Leaf Value 雖然降低這批證明局面的 Root MSE，卻未改善同一 DDQN prior 的最終動作排序。Root Value MSE 的分母為 27 個必勝及三個必敗。Unknown 與單純拒絕短期敗局的防守題只計其有根據的診斷。[逐棋面 Prior、Visits、Q 與方向](fixed.csv) · [分層對照](fixed_summary.csv) · [固定題圖](fixed.png)

保持 AZ Value 時，DDQN-P 低於 AZ-PV，顯示 DDQN Prior 在這個棋例分布的排序較弱。保持 DDQN Prior 時，移除未知葉估值的 P0 有較高的命中率。這個比較沒有 Uniform Prior，也未單獨剝離 Raw DDQN 和 P0 之間的 Tactical Filtering 與 Radius 2 差異。

τ=0.1／0.2／0.5 的小樣本各使用六個已知正解及兩個 Unknown。P0 在 512 次皆為 4／6，在 1,024 次依序為 4／6、4／6、5／6。PVQ 在 512 次依序為 4／6、1／6、3／6，在 1,024 次為 3／6、1／6、3／6。P0 保留已完成配對及吞吐量驗證的 **τ=0.2**。0.5 可列為後續對照，現有差距只有一個固定棋例。[Temperature 分層資料](temperature_summary.csv)

## 配對對戰

128 和 1,024 次時，DDQN-P0／DDQN-PVQ 對 Raw DDQN 及 AZ-PV 的每格成績均為 **3–0–1**，各有集中和分散兩個開局。兩個版本的戰績相同，依固定題篩選順序採 P0 作後續代表。這支持完整 Hybrid 策略在這兩個開局有增益，尚不能證明純搜尋的獨立因果效果。分散開局的 0.1／1 秒初篩，每個 Hybrid 對兩個基準都為 1–0–1，且 P0 的多數實際落子由直接勝防完成。增至 1,024 次的固定題收益沒有在這少量勝場上重現。[逐局棋譜](games.csv) · [開局與先後手分層](wdl.csv)

集中開局的 2,048 次補測，P0 對 Raw 是 2–0–0，對 AZ-PV 是 1–0–1。對 Raw 在這個開局較低預算已全勝，對 AZ-PV 未改善。2,048 次的收益目前主要在固定題，未顯示對戰增益。

## Tree Reuse

固定 128／1,024 次對 Raw 的交換配對下，R0、R1、R2 各預算皆為 3–0–1。R1／R2 在 128 次的搜尋根命中均為 13／17，在 1,024 次均為 9／12。1,024 次每個搜尋決策的中位 neural evaluations 為 R0 443、R1 264、R2 205.5。固定預算的 wall-clock 時間受對局排程與 batch shape 影響。分散開局的 1 秒初篩沒有命中，因此另補同一集中開局的 1 秒對照。

集中開局 1 秒對照中，R0／R1／R2 各為 **2–0–0**，R1／R2 各命中 9／11 個搜尋根。新增模擬數中位數為 619／640／616，neural evaluations 為 513／481／485。R2 的最大實際歷史占比為 12.5%。R1 在這組 1 秒條件為 30.6%，固定 1,024 次的紀錄最高曾為 67.9%。集中開局出現 R1／R2 的歷史最愛與 fresh-only 偏好衝突 1／2 次，有效訪問數的最後選擇仍與 fresh-only 相同。這組只涵蓋一個開局。

R2 已驗證在完整預算時歷史權重最多 20%。人工測試以 100,000 次歷史訪問佔住舊錯著，R1 選擇仍由歷史主導，R2 只保留 32 單位舊權重，128 次新增搜尋選出正解。逾時／取消的占比按實際完成數計算。保留樹時沿實際落子走到有效分支，模型或設定不一致時拒絕沿用。唯一必要防守的獨立 Pre-search 仍執行 action 4，防守本身零模擬。當手另外支付對手節點的 128 次及 129 次推論，約 0.371 秒。走已探索回應可命中，未探索回應重新建樹。此成本與結果獨立於進階對戰。[固定前綴](reuse_prefix.csv) · [強制防守 probe](forced_probe.json) · [各開局搜尋成本](match_cost_by_opening.csv)

## Frozen Self-Play 吞吐量

同一 DDQN-P0 版本自我對弈。R1 和 R2 的先前配對得分與整體神經推論中位數均相同，吞吐試驗優先保留有歷史權重上限的 R2。Batch 20 每格跑相同的 20 個開局與 seeds。Batch 1 每格跑同清單前四個開局，故兩種批次的吞吐比也受樣本組成影響。

| 追加模擬 | Tree | Batch 20 局／小時 | Batch 20 positions／秒 | 4 小時推估 | 8 小時推估 |
| --- | --- | ---: | ---: | ---: | ---: |
| 512 | R0 | 915 | 4.33 | 3,660 局／62.4k positions | 7,321 局／124.8k positions |
| 1,024 | R0 | 461 | 2.33 | 1,846 局／33.5k positions | 3,691 局／67.0k positions |
| 512 | R2 | 623 | 3.49 | 2,492 局／50.2k positions | 4,984 局／100.4k positions |
| 1,024 | R2 | 429 | 2.12 | 1,716 局／30.6k positions | 3,433 局／61.1k positions |

在 1,024 次，Batch 20 的 R0／R2 分別達 1,772／1,666 simulations/s，1,413／1,266 neural evaluations/s，effective batch size 11.0／10.2。R2 有 253／273 個搜尋根命中，但相較 R0 的 GPU forward 時間由 35.5 增到 36.9 秒，CPU／排程及記錄時間由 109.2 增到 118.9 秒。單樹 arrays 峰值由 4.09 增至 11.22 MB。PyTorch GPU allocated 峰值兩者約 18.0 MB，度量不含 CUDA context 及 allocator 的保留空間。Batch 1 在 1,024 次的 R0／R2 約 178／195 局／小時。R2 在單局有潛力，本次 Batch 20 的兩個預算則皆降低端到端生成量。[原始吞吐量與 CPU／GPU 成本](throughput.csv) · [4／8 小時推估](throughput_estimates.csv) · [效率圖](throughput.png)

若以今晚資料生成量為優先，**DDQN-P0、512 次、Batch 20、Fresh Tree** 是本輪支持的起點。1,024 次可作較高預算比較，固定題多一個命中。這些推估只涵蓋本次 frozen 生成路徑與開局分布，正式訓練的 optimizer、replay、checkpoint、評估與探索規格會改變實際速度。[逐局推論與模擬用量](selfplay_game_costs.csv)

## 規模與限制

78 局配對有 20 種完整棋譜。96 局吞吐量 Self-Play 有 70 種完整棋譜。重複的開局與棋譜會限制推廣。現有結果支持保留 R2 作受控推論選項。本輪的 Batch 20 資料生成優先採 R0。沒有量到高預算可穩定提升棋力的證據，也未比較暫定訓練 Loss、Opponent Pool 或 Replay 規格。

固定題啟動至補充對戰結束，實際歷時 **22 分 57 秒**。四段 launcher 合計約 **22 分 24 秒**，包括各段載入、推論、記錄及驗證 checkpoint SHA-256。回歸和輸出報表另計。[啟動、預算及實際耗時](match_config.json) · [獨立驗證](validation.md)
