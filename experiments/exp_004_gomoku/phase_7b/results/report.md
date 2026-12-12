# EXP-004 Phase 7B · Final Model Evaluation

## 固定棋例與訓練資料

核對初始 Enhanced DDQN、全部 15 個正式里程碑與 latest。17 個檔案的權重 tensor SHA-256 各異。沿用 69 個舊棋例，另以 124,421 個正式資料 D4 keys 和既有棋例排除生成 24 個新棋面。共 70 題有動作正解，其中 20 題屬新組。立即勝、唯一防守、3／5-ply 強制勝及有限 horizon 內的深層防守分開計分。Unknown 只報搜尋診斷。立即勝或受證明的局面勝敗值與深層防守標籤分開使用。[模型與完整案例](setup.json) · [重跑及證明方法](../README.md)

| 時間點 | Raw | Raw + Tactical | P0-512 | 新題 Raw | 新題 P0-512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始 | 54／70 | 55／70 | 59／70 | 16／20 | 17／20 |
| 0.52 小時 | 69／70 | 69／70 | 67／70 | 19／20 | 18／20 |
| 1.03 小時 | 70／70 | 70／70 | 69／70 | 20／20 | 19／20 |
| 2.56 小時 | 70／70 | 70／70 | 65／70 | 20／20 | 18／20 |
| 5.13 小時 | 70／70 | 70／70 | 69／70 | 20／20 | 20／20 |
| latest | 70／70 | 70／70 | 68／70 | 20／20 | 20／20 |

Raw 在約 1.03 小時達到這組固定題的天花板，後續 checkpoint 命中率持平。P0-512 在近天花板時出現額外錯誤，歷史較難題仍有預算與排序問題。固定題的早期飽和限制其後續選模能力。Action-Q 誤差只按確切勝著計算，與局面上裁切 max Q 的誤差分欄。PV 的低 Root Value MSE 即使存在，也需與實際動作品質一併判讀。[完整固定結果](fixed.csv) · [分層診斷](fixed_summary.csv) · [篩選曲線](checkpoint_screening.png)

首 20 個有更新的 rounds 與最後 20 個 rounds 的平均 TD Loss 為 0.01538 和 0.01077，Policy Loss 為 2.256 和 1.999，Gradient Norm 為 0.495 和 0.381。這兩段的平均 Q 下界由 −4.54 變成 −8.19，平均上界由 1.48 變成 1.56。合法搜尋 prior 仍採未裁切 Q，TD target 繼續使用裁切。這些診斷和資料分布共同改變，單一 loss 下降或 Q 更分離不足以判斷棋力。正式訓練缺少純 TD 續訓控制組，觀察到的進步不能單獨歸因於 Policy Distillation。[逐輪曲線資料](learning_curves.csv) · [運算與訓練曲線](learning_curves.png) · [對手與 Curriculum](training_mix.png)

正式訓練累積 6,420 局、120,824 transitions、28,956 updates 和 3,718 萬次 simulations。納入 policy loss 的新資料有 54,462 筆（45.1%），分為搜尋證據 37,377、唯一防守 10,665、立即勝 6,420。321 個輪次紀錄中的累積 canonical state unique ratio 平均為 89.8%，累積 unique 棋譜比例維持 100%。黑勝 3,796、白勝 2,624。累積有效時間換算為 801 games、15,069 transitions、3,611 updates／小時。Self-Play 的 CPU bookkeeping、GPU inference、transfer 累積約 4.36、2.43、0.74 小時。Optimizer 約 0.31 小時，GPU peak 約 260 MiB。這些統計描述訓練時不同模型造訪的狀態。

## Checkpoint 篩選與 Holdout

136 局初篩使用兩個共同開局。依預先設定的排序，Raw 提名 `t108850`（7.22 小時，對初始 Raw 3 勝 1 敗）。P0 提名 `t31701`（2.05 小時，對初始 P0 4 勝 0 敗）。`latest`（8.02 小時）入列以檢查晚期退化。初篩每個對照僅有兩個 opening clusters，作用是縮小候選範圍。三個入選 checkpoint 在 Raw 固定題都是 70／70。[完整篩選排名](selection.json) · [Holdout 設定](holdout_plan.json)

| Checkpoint | Active 時間 | Games | Updates | 檔案 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `transition_31701.model.pt` | 2.05 h | 1,820 | 6,675 | `6ecd958dd42429ed4e63f2c68598939c649a65cad98a937643062abbe28cff4f` |
| `transition_108850.model.pt` | 7.22 h | 5,840 | 25,962 | `09e5034122c5156afd2a39863512e4eb585030c6f54cc99113da311879f8aaf2` |
| `latest.model.pt` | 8.02 h | 6,420 | 28,956 | `8e06518cc52d74393927cef6224ea177e64bdb2acd481e003be621b4d0ba8655` |

檔案皆位於本機 `tmp/exp004_phase7/formal/`。[17 個檔案與權重雜湊](setup.json)

### 主要對戰

固定預算為每手 512 次新模擬，完成直接勝防時可為零。每列 40 局來自 20 個共同 Holdout 開局，各交換先後手，列內棋譜均相異。Score 採勝 1、和 0.5、敗 0。95% 區間按開局與 seed 配對重抽，並連結跨開局的相同棋譜。初篩與確認分開。棋力比較以凍結的模型與賽制為條件。

| 主體 | 對手 | 勝／和／敗 | Score | 開局叢集 95% 區間 |
| --- | --- | ---: | ---: | ---: |
| Raw `t108850` | 初始 Raw | 23／0／17 | 57.5% | 47.5–67.5% |
| Raw + Tactical `t108850` | 初始 Raw + Tactical | 23／0／17 | 57.5% | 47.5–67.5% |
| P0 `t31701` | 同模型 Raw + Tactical | 24／0／16 | 60.0% | 52.5–70.0% |
| P0 `t31701` | 初始 P0 | 23／0／17 | 57.5% | 50.0–65.0% |
| P0 `t31701` | Enhanced AZ 2,400 Enhanced PUCT | 33／0／7 | 82.5% | 72.5–92.5% |

Raw 提名與初始模型的比分偏正，這組區間仍涵蓋五成。保持相同網路且兩側都啟用 Exact Tactical Filtering 時，P0-512 在共同棋局得到 60%，提供規則之上的規劃增益證據。對初始 P0 的勝率優勢較小，區間下緣為五成。兩側皆用 512 次模擬時，對 Enhanced AZ 的差距明顯較大。固定模擬比較控制搜尋步數，等時間結果另見下節。[WDL 與區間](wdl.csv) · [連通 cohort 的 Relative Elo](relative_elo.csv)

次要固定預算對戰中，`t31701` P0 對 Classical Alpha-Beta 為 13／0／3，對 Pattern 為 15／0／1，對 C2 為 16／0／0。各用 8 個開局，Alpha-Beta 的上限是 1,000 nodes，C2 採 512 simulations。Raw 與 Raw + Tactical 對初始版本各自的 40 局中，有 10 組同座位產生完全相同的棋譜，所以兩列不可當成獨立重複實驗。[棋譜與逐手決策](games.csv) · [走法明細](decisions.csv)

### 工作用 Checkpoint

- **低延遲選 `latest` Raw。** 三個 finalist 在相同 20 個開局對初始 Raw，`latest` 為 25／0／15，`t108850` 為 23／0／17，`t31701` 為 22／0／18。`latest` 的區間為 54.9–72.5%，在這組確認中支持 Raw 棋力改善。它與原提名單獨交手打成 4／0／4，兩個後期 checkpoint 的差距仍不明確。用 Holdout 做最後選擇也會使 62.5% 的估計偏樂觀。
- **規劃選 `t31701` 作搜尋參考。** 它對同模型 Raw + Tactical、初始 P0 和 Enhanced AZ 都有完整 40 局。在三方共享的 8 個開局對初始 P0 時，`t31701` 與 `latest` 同為 9／0／7，`t108850` 為 7／0／9。`latest` 在直接互打的小組以 5／0／3 領先 `t31701`，含一局重複棋譜。這保留了 `latest` 作規劃候選，尚不足以建立兩者明確排序。

固定題 Raw 的早期飽和、後期 Raw 較好的配對得分，以及各時間點 P0 的波動是三種不同觀察。目前未見單調棋力曲線，也沒有足夠證據斷言最後 checkpoint 整體退化。可比較的 512 Fresh 規劃連通群內，Relative Elo 給 `latest` 約 1,206、`t31701` 約 1,192，對照的初始 P0 約 1,144。前兩者差距與配對樣本都小。Raw 是另一個連通群，`latest` 約 1,044、初始 Raw 約 956。各群獨立定錨。次要比較出現全勝時，描述性 bootstrap 會退化為單點，不能解讀為沒有不確定性。[共同對照比較](checkpoint_confirmation.csv) · [各連通群 Relative Elo](relative_elo.csv)

## 搜尋預算與 DDQN Value

`t31701` 用共樹快照比較五種預算。93 題中有 27 題直接戰術決策，實際 simulations 為 0。剩餘 66 題為一般搜尋。Coverage、搜尋深度及推論數以下只統計一般搜尋。Correct mass 是 70 個有動作正解棋面的平均，Root Value MSE 只用 51 個有精確 ±1 證明的棋面。深層防守只由固定 horizon 標籤判定。

| Simulations | 命中／70 | 新題／20 | Correction／Regression | Correct mass | Root Value MSE | Coverage 中位 | Max depth 中位 | NN evals 中位 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 70 | 20 | 0／0 | 70.3% | 0.369 | 28.3% | 3 | 127 |
| 512 | 69 | 20 | 0／1 | 68.1% | 0.369 | 99.4% | 4.5 | 410 |
| 1,024 | 64 | 19 | 0／6 | 71.8% | 0.347 | 100% | 5 | 878 |
| 2,048 | 65 | 20 | 0／5 | 76.6% | 0.283 | 100% | 6 | 1,858 |
| 4,096 | 64 | 19 | 0／6 | 83.3% | 0.174 | 100% | 6 | 2,598 |

同一個 checkpoint 的 Raw 已答對全部 70 題，所以這個子集沒有 Search Correction 的空間。更多搜尋增加累積正解 mass、覆蓋率並降低可驗證的 Root Value Error，卻沒有維持 Max Visits 的 Top-1 正確率。固定題所需時間受並行評估等待影響，以下用單局 batch 1 對戰量測實際延遲。[逐棋例與預算](scaling.csv) · [各類別摘要](scaling_summary.csv)

有限的 PV 覆核包含 16 題，其中 4 題是規則直接落子。512 下 PV 與 P0 都中 16／16。1,024 下 PV 中 16／16，P0 中 15／16。PV 在 12 個精確值棋面的 Root Value MSE 為 0。比較子集的 P0 MSE 約 0.33。排除直接決策後，PV 的推論次數中位數由 P0 的 403／864 降為 174／269，Coverage 中位數從約 80／100% 變為 1.3／1.7%。新網路的 DDQN leaf 在這個選題有局部優勢，搜尋大幅集中，少量戰術題不足以決定一般對戰是否能取代 P0。[同題 PV 比較](pv_matched.csv)

固定預算對戰的同一兩個開局比較中，512→2,048 讓 `t31701` 對初始 P0 的結果由 2／0／2 到 1／0／3，對 Enhanced AZ 由 4／0／0 到 3／0／1，對 Alpha-Beta 都是 3／0／1。前兩個比較的雙方都增加 simulations，只有 Alpha-Beta 的固定 1,000-node 預算保持不變。這 12 組配對缺乏高預算棋力增益訊號，也不足以排除其他開局上的改善。因而把 512 保留為目前較有證據的規劃參考，128 可作低成本候選。[預算與 Reuse 的成對差](paired_deltas.csv)

## Tree Reuse 與等時間

固定 512 的 R0／R2 對照用六個共同開局對初始 P0。R0 為 7／0／5，R2 為 6／0／6。R2 的 105 次一般搜尋中有 92 次命中保留樹（87.6%），28 次新舊首選有衝突，完整搜尋的歷史有效權重占比最高 20%。推論次數中位數由 R0 的 477 變為 R2 的 472。樹陣列 peak payload 由約 2.49 MiB 變為 2.90 MiB。兩組各自在不同並行規模下完成，所以固定預算的逐手時間差含不同的批次等待，不能據此估計 R2 的單局加速幅度。[逐手診斷](decisions.csv) · [固定前綴探針](reuse_prefix.csv)

| 每手上限 | 對初始 Raw | 對 Enhanced AZ | 對 Alpha-Beta |
| ---: | ---: | ---: | ---: |
| 0.1 s | 1／0／1 | 2／0／0 | 1／0／1 |
| 1 s | 2／0／0 | 3／0／1 | 1／0／1 |
| 5 s | 2／0／0 | 2／0／0 | 2／0／0 |

表列 Fresh P0，勝／和／敗。每格只用一個共同比較開局，唯 1 秒對 AZ 多一個開局供 R2 配對。原生 Raw 依其正常速度動作。P0 的一般搜尋完成 simulations 中位數在 0.1 秒為 57–58，1 秒對 Raw／AZ 為 608，對 Alpha-Beta 為 1,502，5 秒為 2,845–2,963。便宜的 exact returns 和對手造成的不同局面都會改變實際完成量。固定 R0 計時組的 P0 無 fallback，最大 deadline 超額 11.5 ms。5 秒組全勝只有每個對手一組交換先後手，無法據此估計普遍的勝率曲線。[對戰延遲與實際預算](latency.csv) · [預算及時間圖](search_and_latency.png)

Classical Alpha-Beta 在 0.1／1／5 秒對 P0 的節點數中位數為 484／5,067／25,215，完整迭代深度中位數為 2／2／3。P0 的樹最大深度中位數分別為 5.5／9.5／10；部分分支可走得更深，兩個深度指標的定義不同。

1 秒對 AZ 的四局，R0／R2 同為 3／0／1。一般搜尋的中位完成次數為 608／584、neural evaluations 487.5／509。R2 於 48 次一般搜尋命中 42 次，歷史權重的實測最大占比約 19.3%。這個等時間小樣本未顯示 Reuse 增益，建議採 **512 simulations、Fresh Tree** 作為規劃基準，保留 R2 作可切換診斷。完整 512 次的歷史權重限制通過。時間提前截止時，歷史占比仍須根據完成量重算。獨立 Forced Move Pre-search 保留原本零模擬的唯一防守，對手節點額外做 128 次模擬與 129 次推論，計入當回合 0.218 秒，已探索回應命中、未探索回應建立 fresh tree。[Forced Move 探針](forced_probe.json)

20 個無立即戰術的開局上，`latest` 的暖機 batch 1 Raw／Raw + Tactical 延遲中位數為約 1.46／1.53 ms。這是單機代表性開局的原生決策量測，與批次固定預算對戰分開。[原生決策延遲](native_latency_summary.csv)

## 驗證與限制

驗證 17 個 checkpoint 的檔案與 tensor SHA-256、獨立棋例 proof、搜尋引擎的共樹快照回歸，以及 592 局的合法前綴、逐手走法、策略身份、預算和終局。共 490 份不同的完整棋譜、13,357 筆逐手決策、4,743 筆 checkpoint 固定題結果及 497 筆追加預算結果。回歸測試 268 項全數通過，耗時 58.49 秒。固定棋例用時 4 分 29 秒，主對戰與後續搜尋診斷 47 分 23 秒，兩者共 51 分 51 秒，原生決策 microbenchmark 與回歸測試另計。硬體為 RTX 4070 SUPER。[驗證計數](verification.json) · [環境](runtime.json) · [固定棋例執行紀錄](fixed_exit.json) · [正式評估執行紀錄](full_exit.json) · [回歸紀錄](regression.log)

預算比較、PV 與 Reuse 的覆蓋仍小，尤其 5 秒只有一組開局，入選模型的晚期規劃排名也有不確定性。主要結論限於本次凍結 checkpoint、對手、合法開局與資源條件。所有結果來自已凍結權重。
