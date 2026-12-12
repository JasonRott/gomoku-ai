# EXP-004 Phase 6 · Comparative Evaluation

Enhanced DDQN 1M 是本輪低延遲首選。Enhanced PUCT 在較高固定模擬數下有可見增益，並在 5 秒樣本領先 Classical Alpha-Beta。其對 DDQN 的等時間證據仍不足以認定有優勢。

## 比較方式與來源

固定模型包括兩個 1M DDQN、Original AlphaZero 4,000 Pure PUCT，以及 Enhanced AlphaZero 2,400 的 Raw／Pure／Enhanced PUCT。Classical 對照包含 Random、Tactical、Pattern Heuristic、Alpha-Beta 與 C2。追加 Neural AB-P 與 AB-PV，以同一 Enhanced AZ 2,400 模型做 prior 排序。固定棋例加入同過濾、同 Pattern 評估的 AB-Tactical，以比較只有 ordering 改變的效果。各策略的評估隔離、資料重用鍵與重跑方式見[方法與設定](../../README.md)。

正式結果區分三個來源群。Phase 3 既有 1,000-node、depth-4 配對是其獨立 cohort。Phase 5 與 Phase 5B 的固定 128／2,048 配對沿用模型和預算設定，Alpha-Beta 分別為 256／1,024 nodes。等時間只合併相同 cutoff 和策略的 batch 1 配對。Elo 由同預算下連通的對戰群估計，開局及 seed 為 WDL bootstrap 的抽樣單位。固定模擬數與 node 並非等計算量，既有 phase 的人為搜尋等待也可能影響時間記錄。[WDL Matrix](wdl_matrix.csv) · [Relative Elo](elo.csv) · [逐開局、顏色、來源統計](wdl.csv)

## 代表策略與搜尋增益

Phase 3 的七開局配對中，Enhanced DDQN 對 Original DDQN 為 11–0–3，對 Pattern 與 1,000-node Alpha-Beta 都為 12–0–2。新 0.1 秒條件下，Enhanced DDQN 對 Enhanced AZ Raw、Pattern、Classical Alpha-Beta 與 Pure PUCT 各為 3–0–1，對 C2 為 4–0–0。重用的第三個開局中，DDQN 對 Enhanced PUCT 為 2–0–0。Sample size 及直接交手限制如實保留。

下表是 2,400 局 Enhanced PUCT 的勝–和–敗。「—」表示這格未測。不同預算欄的配對數和開局覆蓋可不同。

| 對手 | 128 次 | 2,048 次 | 0.1 秒 | 1 秒 | 5 秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 同模型 Raw | 10–0–4 | 12–0–2 | 2–0–0 | 11–0–3 | 2–0–0 |
| 同模型 Pure | 2–0–2 | 3–0–1 | 3–0–1 | 3–0–1 | — |
| Enhanced DDQN | 6–0–8 | 10–0–4 | 0–0–2 | 6–0–8 | 1–0–3 |
| Classical Alpha-Beta | 8–0–6 | 11–0–3 | 1–0–1 | 7–0–7 | 5–0–1 |
| Pattern Heuristic | 3–0–3 | 4–0–0 | 2–0–0 | 0–0–2 | 2–0–0 |
| C2 | 6–0–0 | 4–0–0 | 2–0–0 | 2–0–0 | 2–0–0 |
| Original AZ 4,000 | 6–0–0 | — | — | — | — |

固定模擬數欄相對 Raw 的優勢，在 1 秒也出現。由於 Enhanced 包括 Radius 2 和戰術規則，這個差異是整合策略效果。Pure 對同模型 Raw 在兩個共同開局、128 和 2,048 各為 3–0–1，提供小樣本的純 PUCT 增益。5 秒仍未在等時間條件下超過 DDQN。1 秒與 Classical Alpha-Beta 的 7–0–7 來自七個開局，描述性區間約 21%–79%。5 秒的 5–0–1 只涵蓋三個開局。該預算未建立跨全部強策略的穩定排名。[延遲與棋力曲線](time_strength.png)

## Neural Alpha-Beta 對戰與運算

下表為新增 Neural AB 組的勝–和–敗，從列上策略看結果。0.1 秒每格一個開局，1 秒對 Enhanced PUCT 有兩個開局，其他多為一個。5 秒只測兩組代表配對。

| 預算 | 策略 | Classical Alpha-Beta | Enhanced PUCT | Enhanced DDQN |
| --- | --- | ---: | ---: | ---: |
| 0.1 秒 | AB-P | 1–0–1 | 1–0–1 | 1–0–1 |
| 0.1 秒 | AB-PV | 0–0–2 | 0–0–2 | 0–0–2 |
| 1 秒 | AB-P | 1–0–1 | 0–0–4 | 1–0–1 |
| 1 秒 | AB-PV | 0–0–2 | 0–0–4 | 1–0–1 |
| 5 秒 | AB-P | — | 1–0–1 | — |
| 5 秒 | AB-PV | 0–0–2 | — | — |

1 秒時 AB-P 在同開局對 AB-PV 為 2–0–0。Neural AB 對戰組內，1 秒預算下排除直接落子後，Classical Alpha-Beta、AB-P、AB-PV 的中位節點數約為 4,845／1,749／657，completed depth 為 2／2／1.5。Enhanced PUCT 中位數為 559 次 simulations，最大路徑深度中位數為 7。Alpha-Beta 的 completed depth 代表已完成的迭代層，PUCT 深度是走訪到的最深路徑。兩種計數各自反映搜尋方式。

在同組 1 秒對局，AB-P 和 AB-PV 的中位推論時間為 0.628／0.939 秒。0.1 秒時 AB-PV 的 14 手非直接決策全部 fallback，該組可反映短預算下實際決策品質。AB-P 有一手 fallback，發生於首次模型推論，整手耗時 285.9 ms，其中推論 284.0 ms。此冷啟動照實計入。DDQN 在這些配對的等時間各檔實際決策中位數約 1.6–1.7 ms。[每手原始資料](decisions.csv) · [搜尋量、延遲、fallback 與超額](efficiency.csv)

## 固定深層棋例

使用 Phase 5B 的 35 個有證明棋面，包括 27 個 3／5-ply 必勝和 8 個短期唯一防守。五種策略各測兩個預算，合計 350 次決策。命中 34 題的策略皆解出 27 個必勝及 7 個必要防守。

| 策略 | 0.1 秒命中 | 1 秒命中 | 1 秒 nodes／simulations 中位數 | 1 秒搜尋深度中位數 | 1 秒推論中位數 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical Alpha-Beta | 34／35 | 34／35 | 4,938 nodes | 2 | 0 |
| AB-Tactical | 34／35 | 34／35 | 4,101 nodes | 2 | 0 |
| Neural AB-P | 34／35 | 35／35 | 1,567 nodes | 2 | 613 ms |
| Neural AB-PV | 0／35 | 35／35 | 523 nodes | 1 | 933 ms |
| Enhanced PUCT | 35／35 | 35／35 | 1,605 sims | 6 | 718 ms |

AB-P 在 1 秒多解一個必要防守，以約 38% 的 AB-Tactical 節點數達到相同的中位 completed depth。中位 cutoff rate 為 96.6% 對 94.7%。在 0.1 秒，AB-P 的 cutoff rate 反而較低，且命中數持平。此 rate 為 cutoffs 除以展開的 internal nodes，受截停位置、樹形及 terminal leaves 影響。現有結果支持排序對特定預算和棋例有效，還不足以推廣為整體棋力或單手速度提升。

AB-PV 在 0.1 秒的 35 題都未完成第一層，延遲中位數為 101.1 ms，其中推論 96.7 ms。它在 1 秒補回命中，但完整配對仍弱於 AB-P 和 Enhanced PUCT。單用相同 Neural Prior 的 Alpha-Beta 已能達到 1 秒固定題天花板，追加 Neural Value 的成本在目前逐葉推論下未轉化為可見棋力。[各題正解、Nodes、Cutoff 與時間](neural_fixed.csv) · [依題型分層](neural_fixed_summary.csv) · [固定棋例圖](neural_ab.png)

## 實驗規模、成本與後續判斷

保留 528 局，其中新增 102 局，重用 Phase 3 的 210 局、Phase 5 正式的 46 局及 Phase 5B 的 170 局。完整棋譜共有 426 種，102 局屬額外重複。所有棋譜獨立重播，4,682 手有逐手記錄可核對。Phase 3 歷史檔只有分座位單局成本與部分搜尋序列，單列於歷史成本表。這些平均值不拿來充當單手中位數。Elo 的樣本配置不均，例如 1 秒的 Pattern 只和 Enhanced 打兩局，排名受這種稀疏連線影響。[原始及重用棋譜](games.csv) · [完整棋譜計數](trajectories.csv) · [歷史成本](phase3_archived_costs.csv)

RTX 4070 SUPER 的新對戰約 **18 分 20 秒**，連同 350 次固定棋面決策約 **21 分 01 秒**。Phase 5 稽核連同兩輪 Phase 6 評估從第一批啟動到最後輸出歷時 **22 分 06 秒**，未含其後 Notebook 或回歸。已保存各輪 launcher wall time、實際單手成本與時間超額。[設定與耗時](config.json) · [驗證紀錄](validation.md)

- **低延遲。** 保留 Enhanced DDQN 作強基準與快速決策候選，並保留 Pattern 供無模型的快速對照。它們提供與 Neural MCTS 不同的速度和局勢行為。
- **較長搜尋與 Planning。** 在相同模型的等時間對照中，Enhanced PUCT 是較有證據的 Planning 候選。保留 Classical Alpha-Beta 作速度、exact tactics 及水平比較。Neural AB-P 可保留作獨立搜尋／Teacher 候選，優先驗證它能解哪些 PUCT 較難的題。AB-PV 目前的低預算成本與對戰結果不支持優先使用。現有棋譜無法推論 Teacher 產生的資料品質。
- **證據缺口。** 5 秒的直接配對、Neural Alpha-Beta 的 openers、checkpoint 數與非戰術長程局面都有限。高預算對 DDQN 的固定模擬數收益尚未在等時間重現。Phase 7 的最終架構仍由後續規格決定。[Phase 5 歷史標籤與訓練預算建議](../../../phase_5/results/historical_audit/report.md)
