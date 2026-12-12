# EXP-004 Phase 7C · Playing Strength Benchmark & Search Profiling

## 實驗口徑

所有正式對局由空棋盤開始，15×15 Freestyle，每手 3 秒、batch 1。搜尋以 wall-clock 截止，Raw 與非搜尋策略以原生速度決策。Native 保留原生政策。Stochastic 在少量前期實際落子從合格候選抽樣，保留原本的精確戰術決策。以共用開局之外的獨立配對 seed 提供重抽單位，棋譜的相同與統計單位的相依性分別處理。

Phase 7C 使用既有凍結權重及正式策略介面。Elo 模型含黑方效應，和棋給半分，Enhanced DDQN 1M 於各 cohort 定錨 1,000。Ridge 參數和原始 seed 敏感度一併供檢查。空盤結果只描述這個起始狀態與各 cohort 的決策規則。[賽程與估計口徑](README.md)

8 局成本試跑中，用於配置核心對戰的子集中位耗時 73.60 秒，據此配置 100 局 Stochastic 核心配對。單獨的開局 pilot 對同一小組做 top-1／2／3 比較，8 個前綴中分別得到 5／7／7 種棋譜。top-2 替換了 14 手原生決策，top-3 替換了 17 手。採用前六手 top-2，未在正式結果出現後調整。

Rapfi 驗證使用正式 250615 版、Windows AVX2、單執行緒、32 MiB hash、Freestyle 和官方深度上限 99。核准設定使用 `square3_line4` 候選並關閉棋譜資料庫。第一手由 `BEGIN` 或當前實際棋面開始，之後 Piskvork 傳遞各回合完整棋面，所有落子均由引擎回傳。固定版本的 SkillMovePicker 在降低 skill 時以時間播種，原生正式強度不啟用這個 handicap，因此未用它建立可重現的 Stochastic 榜。[Rapfi 固定版本 SkillMovePicker](https://github.com/dotb1ue/rapfi/blob/250615/Rapfi/search/skill.h)

## Native Strength

74 局有 63 份不同棋譜，分屬 37 個色序配對 seed blocks。黑方 46 勝、白方 28 勝。Ridge 擬合的黑方效應約 +131 Elo。線性規劃檢出分離，部分策略只在相鄰初篩邊上各打一組交換先後手。Neural AB-P 的 Native 點估計最高，但只下了 4 局，將 ridge 從標準值的四分之一變為四倍時，分數由 1,985 變為 1,356。這組資料無法確認全局第一。核心策略中 latest PV 的點估計最高，約 1,236，條件 bootstrap 95% 區間為 1,186–1,300，名次範圍 4–6。latest P0 對同權重 PV 為 2 勝 2 敗，兩組 seed 只走出兩份棋譜，而且四局均由白方取勝。t31701 的 P0 與 PV 亦各勝兩局，均由黑方取勝。latest P0 對 latest Raw + Tactical 為 4 勝 0 敗，黑白各勝兩局。[Native Elo](results/elo_native.csv) · [Native 對戰矩陣](results/head_to_head_native.csv)

### Rapfi

Rapfi 在 22 局正式對戰有 13 勝、9 敗，18 份不同棋譜。以下 WDL 從 Rapfi 視角列出。

| 對手 | Rapfi W–D–L | Rapfi 執黑勝–負 | Rapfi 執白勝–負 | 不同棋譜 |
| --- | ---: | ---: | ---: | ---: |
| Enhanced DDQN 1M | 1–0–1 | 1–0 | 0–1 | 2 |
| latest Raw + Tactical | 4–0–0 | 2–0 | 2–0 | 4 |
| t31701 P0 | 4–0–0 | 2–0 | 2–0 | 4 |
| latest P0 | 2–0–2 | 2–0 | 0–2 | 2 |
| t31701 PV | 2–0–2 | 1–1 | 1–1 | 4 |
| latest PV | 0–0–4 | 0–2 | 0–2 | 2 |

latest PV 的四勝只有兩份棋譜，兩個色序各重複一次。這些結果能描述核准版引擎在 3 秒空盤條件下走出的對局，棋力差距仍無法穩健識別。對 t31701 PV 的兩個 seed blocks 給出由 0 到 1 的配對得分區間。Rapfi 的條件相對 Elo 僅供本次 Native 比較，競賽強度仍為 Unknown。[Rapfi 逐配對統計](results/rapfi_benchmark.csv)

## Stochastic Robustness

136 局有 117 份不同棋譜。黑方 83 勝、白方 51 勝、和棋 2 局。100 局核心配對有 82 份不同棋譜，前六手有 60 種序列。前六手的有限抽樣合計替換了 229 手。相同配對的兩色對局組成一個 seed block，全 cohort 共 68 個 blocks。來自不同 seed 的相同棋譜仍保留在配對分析中。

在事先固定的 100 局核心配對中，每組為 10 個 seed blocks，各交換先後手。兩個 checkpoint 的 PV 各以 16 勝 4 敗擊敗同權重 P0，分色皆為執黑 10 勝 0 敗、執白 6 勝 4 敗。這是本次 PV 最清楚的正面證據。Native 的同權重對戰在兩個 checkpoint 都打成 2 勝 2 敗。結果支持把 PV 列為目前空盤 robustness 的主要候選，直接取代 Native 的 P0 仍需更多證據。

t31701 P0 對 latest P0 為 13 勝、1 和、6 敗。t31701 PV 對 latest PV 為 11 勝、1 和、8 敗。兩個 PV 的互相配對有 16 局黑勝、3 局白勝和 1 局和棋。latest P0 對同權重 Raw + Tactical 為 12 勝 8 敗，黑白各 6 勝，較 Native 的 4 勝 0 敗溫和。最長一局下滿 225 手，耗時 586 秒。核心 100 局共 2 小時 55 分 36 秒，高於按 pilot 中位數規劃的 2.5 小時。[Stochastic Elo](results/elo_stochastic.csv) · [換色配對得分與區間](results/matchups.csv)

t31701 PV 是 Stochastic 有重複配對支持的領先候選，估計 1,379 Elo（1,259–1,525，名次 2–4）。latest PV 為 1,319（1,211–1,475，名次 3–5）。兩者直接交手連同初篩共 22 局，t31701 PV 的配對得分約 57%，95% 區間約 45–70%。因此兩者的排序仍未定。t31701 PV 對同權重 P0 的得分為 80%（65–95%），latest PV 連同初篩為 82%（68–95%）。latest P0 對 Raw + Tactical 的得分為 60%（40–80%）。黑方效應估計 +111 Elo（56–186）。Initial P0 的 1,594 是全榜最高點估計，但只有 4 局，且此 cohort 也有分離。全策略整體第一仍待確認。[兩個 cohort 的點估計與條件區間](results/elo_intervals.png)

## 實際決策延遲

正式 Native 的 P0／PV 逐手中位數約 3.004 秒，包含精確戰術零模擬落子後，每手 simulations 中位數約 1,012–1,059。latest Raw + Tactical 的中位數約 4.4 ms。Rapfi 的逐手中位數約 0.803 秒，最大 deadline overrun 143 ms，包含外部程序與協定往返。兩個 cohort 共 56 手超過 deadline 10 ms，其中 11 手超過 50 ms。共 8,395 手皆未使用 fallback。延遲、實際搜尋量、直接戰術及引擎返回類別按策略呈現。[逐策略決策效率](results/decision_efficiency.csv) · [逐手診斷](results/decisions.csv)

## Profiling 口徑

從核心實戰最長棋譜取前期及中期前綴，另取核心實戰首個觀察到有立即戰術的合格前綴，以及唯一防守、3-ply 和 5-ply 各一個固定診斷棋例。P0／PV 的固定量為 512 simulations，Alpha-Beta 為 512 nodes。兩種單位各自呈現。3 秒測量同時保留 uninstrumented baseline 和 cProfile run。剖析的 inclusive time 含下層呼叫，exclusive time 只含該函數自身。不同呼叫階層的 inclusive time 不相加。

`DDQNInference` 自身統計拆分編碼、forward 與 transfer，包含現行 CPU/GPU 同步成本。GPU memory 是 PyTorch allocated peak，GPU 利用率是 NVIDIA 裝置整體抽樣。CPU 時間取 process CPU time，並用單獨的固定量 tracemalloc run 觀察 Python allocation。PUCT 的 selection、expansion 與 backup 另用一個有 instrumentation 的中盤 run 計算 inline source bucket，並比對重複送入網路的同棋盤同玩家請求。這些診斷與正式棋力計時分開。

### 中盤量測

硬體為 Intel Core i7-14700F 與 RTX 4070 SUPER。表中數字取自未插樁 run，固定量為各策略的 512 個原生計數單位。AB nodes 與 PUCT simulations 分開解讀。

| 策略 | 固定量耗時 | 3 秒完成量 | 3 秒搜尋量／秒 | 3 秒 neural evals／秒 | 完成或最大深度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| t31701 P0 | 0.884 s | 1,622 sims | 540 | 537 | 10 |
| latest P0 | 0.891 s | 1,587 sims | 528 | 528 | 9 |
| t31701 PV | 0.886 s | 1,543 sims | 514 | 511 | 13 |
| latest PV | 1.027 s | 1,480 sims | 493 | 493 | 16 |
| Classical Alpha-Beta | 0.105 s | 15,089 nodes | 5,028 | 0 | 4 |

- **PUCT 首要瓶頸是 batch 1 推論路徑。** t31701 P0 的中盤 512 次搜尋共 884 ms，forward 578 ms、transfer 與同步 139 ms、編碼與輸出整形 56 ms。三項合計約 87% 的 wall time。獨立 3 秒抽樣中四種 PUCT 的 GPU 裝置利用率約 9–10%，process CPU time 約佔同一個 wall clock 的 90–96%。這些是裝置整體抽樣與單程序時鐘比，無法直接推導 kernel occupancy。中盤 PUCT 增量 PyTorch allocated peak 約 0.45 MiB，固定量 tracemalloc peak 約 2.05–2.13 MiB。
- **PUCT 棋盤與樹簿記是次要成本。** t31701 P0 的固定量 callgraph 中，`enhanced_candidates` 含戰術判定共 644 次、37.7 ms，`Board.make` 1,522 次、10.3 ms，`unmake` 1,522 次、1.7 ms。另一次 line instrumentation 量到 selection／expansion／backup 約 80／63／9 ms。511 次模型請求中有 15 次同棋盤同玩家重複，約 2.9%。僅消除這一組重複，整體加速空間約 2.6%，假設每次推論等成本且 cache 本身免費。
- **Classical Alpha-Beta 的瓶頸是棋型掃描。** 中盤 512 nodes 的 cProfile run 為 253 ms，`patterns.profile` 呼叫 1,026 次，inclusive 221 ms、exclusive 134 ms，約 215 μs／次，主要執行 Python 掃描與 generator expression。同局面的 3 秒量測完成 15,089 nodes，TT 5 hits、1,801 entries。這個局面支持優先改善重複棋型掃描，尚不足以判斷加大 TT 的整體效益。
- **局面會改變瓶頸。** 在獨立 3-ply 棋例，四種 PUCT 在 3 秒內完成 50,928–70,505 simulations，實際僅 3–483 次 neural evaluations。兩個 P0 的速度超過 23,000 simulations/s，主要反映重複的淺層確定回報。實戰直接戰術前綴則四種 PUCT 都以約 0.7 ms、零 simulations 和零推論結束。
- **量測擾動。** 中盤固定量 cProfile 將 t31701 P0 由 0.884 s 提高至 1.100 s，將 Alpha-Beta 由 0.105 s 提高至 0.253 s。正常吞吐量一律取未插樁的 run。完整逐函數資料包含 inclusive／exclusive、call count 和單次成本。[Profiling runs](results/profiling_runs.csv) · [逐函數 callgraph](results/profiling_functions.csv) · [樹內插樁及重複請求](results/profiling_inline.json)

### Phase 7D 候選

優先量測能維持相同輸出和單手 batch 1 語意的推論改善，從 tensor 編碼、裝置同步及 CPU/GPU 搬移著手，再量測模型 forward 與 kernel dispatch。按 t31701 P0 的中盤固定量估算，若 transfer 與同步時間減半，Amdahl speedup 約 1.09×。若 forward 加 transfer 合計減半，約 1.68×。兩者都假設棋面、搜尋量與其餘成本固定。Classical Alpha-Beta 優先驗證局部增量棋型更新的可行性。全面改寫 make/unmake 或擴大 cache 的優先級較低，因本次可省成本較小。單手加速後仍應以等時間配對檢查棋力變化。

## 執行與驗證

正式對局累計用時 4 小時 35 分 56 秒。Benchmark 自啟動、成本及探索 pilot 至輸出共 4 小時 52 分 33 秒。後續 profiling、回歸測試與結果核對用時 4 分 36 秒，合計約 4 小時 57 分。210 局正式棋譜、8,395 手均逐局由獨立棋規重播，核對合法性、終局、色序、策略、已凍結臺帳與探索保護規則。另重播 8 局成本 pilot 與 24 組探索前綴。六個 checkpoint 通過 SHA-256 及載入時的 architecture 檢查。Rapfi 的固定檔案通過 SHA-256，空盤、長連和白方唯一防守三項 smoke test 通過。既有研究測試與四項 7C 專項測試合計 **276 passed**。[驗證紀錄](results/verification.json) · [凍結權重與 Rapfi manifest](results/config.json) · [正式棋譜](results/games.csv)

Phase 7C 完成。Phase 7D 待研究者確認規格。
