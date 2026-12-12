# EXP-004 Phase 5B · Search Effectiveness & Budget Scaling

使用 Pretrained、2,400 局、4,000 局的 frozen Enhanced AlphaZero。三組權重均通過與正式 manifest 的 SHA-256、architecture 和版本核對。此研究把同一模型的 Raw、Pure PUCT、Enhanced PUCT 分開比較，再以 2×2 prior／value 組合估計推論時的邊際效果。[實驗方法](../../search_effectiveness/README.md) · [模型 manifests 與設定](fixed_config.json)

## 固定棋例與搜尋預算

40 個新增棋例有 35 個可計分，包含 12 個 3-ply 必勝、15 個 5-ply 必勝、8 個短期唯一防守。其餘 5 題為 Unknown。必勝標籤對全部合法防守成立，防守標籤表示唯一能拒絕對方接著 3-ply 內證明必勝的動作。兩套獨立證明程序得到一致的完整正解集合。全部新增正解都在 Radius 2 中。保留 29 個既有棋例，其中 15 個立即勝／唯一防守另行計分。Enhanced 在這 15 題皆是零模擬直接決策。[棋例與完整正解](cases.json) · [獨立證明稽核](proof_audit.json)

下表為 35 個已知新棋例的命中數。所有組使用同一棋面及固定 seed。

| Checkpoint | 模式 | Raw | 64 | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 |
| --- | --- | --: | --: | --: | --: | --: | --: | --: | --: |
| Pretrained | Pure | 31 | 31 | 31 | 31 | 31 | 28 | 27 | 25 |
| Pretrained | Enhanced | 31 | 31 | 31 | 32 | 32 | 32 | 35 | 35 |
| 2,400 | Pure | 35 | 35 | 35 | 35 | 35 | 35 | 35 | 35 |
| 2,400 | Enhanced | 35 | 35 | 35 | 35 | 35 | 35 | 35 | 35 |
| 4,000 | Pure | 32 | 33 | 33 | 33 | 33 | 33 | 33 | 33 |
| 4,000 | Enhanced | 32 | 33 | 33 | 33 | 33 | 33 | 33 | 33 |

Pretrained 的 Enhanced PUCT 在 2,048 補回四個 Raw 錯誤的 5-ply 題，4,096 持平。Pretrained 的 Pure PUCT 在 4,096 反而有六題從對變錯。4,000 局兩種搜尋只在一題修正 Raw，64 起就達平台。2,400 局的 Raw 在本題集已有天花板，增加模擬無從提升這個分數。所有標準 PUCT 組在 128 時皆已至少一次造訪每題的某個正解，仍有排名靠後或最後沒有選到的情況。故這組棋例呈現的主要差異在決策排序，不能用未訪問正解單獨解釋。

歷史立即勝防組則可見局部增加預算的利益。Pretrained Pure 由 128 的 13／15 升到 512 的 15／15，2,400 局 Pure 由 128 的 14／15 升到 256 的 15／15，4,000 局 Pure 在 4,096 才由 14／15 達 15／15。新題刻意隔離正式評估／初始訓練資料和 Expert 的 D4 等價類，但仍屬局部構造的有限棋型分布。Raw 的高命中率使它對最強 checkpoint 的增益檢驗力有限。[Scaling 明細、首次訪問、Top-3、PV 與 Q](scaling.csv) · [分層統計](scaling_summary.csv) · [Scaling 圖](scaling.png)

## Inference-time Ablation

下表為相同 11 個新增可計分棋例。所有 PUCT 版本使用相同 Radius 2 與 exact tactical leaves，數字為命中數。

| Checkpoint | 版本 | 128 | 512 | 2,048 | 4,096 |
| --- | --- | --: | --: | --: | --: |
| 2,400 | Standard | 11 | 11 | 11 | 11 |
| 2,400 | Uniform Prior + Neural Value | 0 | 1 | 2 | 2 |
| 2,400 | Neural Prior + Zero Unknown Value | 11 | 11 | 11 | 11 |
| 2,400 | Uniform-zero | 3 | 4 | 4 | 4 |
| 4,000 | Standard | 11 | 11 | 11 | 11 |
| 4,000 | Uniform Prior + Neural Value | 0 | 0 | 1 | 2 |
| 4,000 | Neural Prior + Zero Unknown Value | 11 | 11 | 11 | 11 |
| 4,000 | Uniform-zero | 3 | 4 | 4 | 4 |

有 Neural Prior 的版本在 128 次內都找到全部 11 題的某個正解，首次造訪的中位數是第 1 次模擬。Uniform Prior + Neural Value 僅訪問兩題，Uniform-zero 訪問十題但最後只選對三題。固定 Neural Prior 時，Neural Value 沒有提高這批已達滿分的題目命中率。固定 Uniform Prior 時，Neural Value 比 Uniform-zero 低 18.2–36.4 個百分點。這是該測試集上的 2×2 行為差異，需與對戰觀察一起解讀。

在 4,096 次預算下，2,400 局 Policy-only 的 11 題合計 3,692 次 neural evaluations，Standard 為 9,190，Value-only 為 31,158。Value 被設定為零仍保留真正 terminal／exact leaf 回報。模型計算時間也受樹成長處徑影響。C2 為獨立演算法基準，在較小的六題子集命中由 128 的 0／6 增至 2,048／4,096 的 3／6，不能拿來估單一因素。[完整消融資料](ablation.csv) · [Factorial 對比](factorial.csv) · [消融圖](ablation.png)

2,400 局在全部 40 個新棋例（含 Unknown）中，Pure 的 root coverage 中位數由 128 的 1.42% 升至 4,096 的 2.84%，Enhanced 從 1.56% 升到 4.05%。Pure 的 median mean tree depth 由 2.06 增至 3.76，Enhanced 由 1.27 增至 3.31。4,096 時兩者的 neural evaluations 中位數約 3,471 對 945。Scaling 圖以可計分的 35 題作同一分母。固定診斷因跨局 batch 排程而含等待時間。棋力與單手成本比較使用後續獨立的等時間實驗。

在 `forced5_01`，正解為 row-major action 53。Pretrained 的 Pure PUCT 給該點 28.7% prior，512 次時仍選它。到 4,096 次，動作 98 取得 3,008 次 visits、Q=0.109，正解只有 238 次和 Q=−0.026。Pure 的 root mean value 同時由 −0.012 升至 0.078。Enhanced 在相同較大預算仍選 53，共 3,996 visits、Q=0.931，搜尋 PV 的開頭是 53→160→98。正確性由獨立證明判定。若未來 UI 顯示 Q、PV、Top-3 或跨預算排名，應同時顯示其來源與局部 exact 回報狀態，讓代表路徑和神經搜尋估值可分辨。[逐預算 Top-3 與 PV](scaling.csv)

## 對戰表現

2,400 局 Enhanced PUCT 由固定題在 512／2,048／4,096 的合計 105／105 入選，Pretrained 和 4,000 局分別為 102／105、99／105。各列為 Enhanced 的 W–D–L。128 和 2,048 的 DDQN、Alpha-Beta 及 Raw 各有七個共同開局，其他固定模擬數篩選每格兩個。Alpha-Beta 各欄分別限制 256／512／1,024／2,048 nodes，這些額度只能在各自方法內解讀。C2 採相應的模擬數。[對戰設定](match_config.json) · [逐開局與顏色 WDL](wdl.csv)

| 對手 | 128 | 512 | 2,048 | 4,096 |
| --- | ---: | ---: | ---: | ---: |
| 同模型 Raw | 10–0–4 | 4–0–0 | 12–0–2 | 4–0–0 |
| Pattern | 2–0–2 | 3–0–1 | 4–0–0 | 4–0–0 |
| DDQN 1M | 6–0–8 | 1–0–3 | 10–0–4 | 2–0–2 |
| C2 | 4–0–0 | 4–0–0 | 4–0–0 | 4–0–0 |
| Alpha-Beta | 8–0–6 | 2–0–2 | 11–0–3 | 3–0–1 |

在相同開局的交換先後手配對下，2,048 相對 128 的得分差為 DDQN +28.6 個百分點、Alpha-Beta +21.4、Raw +14.3。以開局和 seed 為單位 bootstrap 的描述性 95% 區間依序為 [＋14.3, ＋42.9]、[＋7.1, ＋35.7]、[0.0, ＋28.6] 個百分點。僅看預算選定後新增的五個開局，DDQN 從 5–0–5 升至 7–0–3，Alpha-Beta 從 6–0–4 升至 7–0–3，Raw 從 6–0–4 升至 8–0–2。開局為固定選樣，區間不涵蓋硬體、模型或新開局的變異。[共同開局預算對比](paired_budget_deltas.csv)

在兩個舊開局上，Pure 對同模型 Raw 在 128 和 2,048 均為 3–0–1，Enhanced 均為 4–0–0。Pure 對 Pattern 從 1–0–3 升至 3–0–1，Enhanced 從 2–0–2 升至 4–0–0。這提供小樣本的純搜尋增益證據。Enhanced 的對戰同時包含縮減候選和直接勝防，Full Legal Raw 與 Enhanced 的差異不能只歸因於多層搜尋。同開局下 2,048 的 Policy-only 對 DDQN 是 2–0–2，Standard 是 3–0–1，兩者對 Raw 均 4–0–0。固定題中移除 Value 可維持滿分，對戰沒有顯示移除後更強。[逐局棋譜](games.csv)

等時間對戰逐局執行、batch 1，計入完整決策呼叫耗時。下表 1 秒的 DDQN、Alpha-Beta、Raw 各為五個開局，其餘每格一個共同開局、交換先後手。

| 對手 | 0.1 s | 0.5 s | 1 s | 2 s | 5 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 同模型 Raw | 2–0–0 | 2–0–0 | 8–0–2 | 2–0–0 | 2–0–0 |
| Pattern | 2–0–0 | 2–0–0 | 0–0–2 | 2–0–0 | 2–0–0 |
| DDQN 1M | 0–0–2 | 0–0–2 | 5–0–5 | 1–0–1 | 0–0–2 |
| C2 | 2–0–0 | 2–0–0 | 2–0–0 | 2–0–0 | 2–0–0 |
| Alpha-Beta | 1–0–1 | 2–0–0 | 5–0–5 | 2–0–0 | 2–0–0 |

AlphaZero 在固定 2,048 次有超過 DDQN 的初步證據。在部署型等時間條件下，同一 checkpoint 對 DDQN 和 Alpha-Beta 均未建立優勢。1 秒組的兩個強對手，各自的描述性成績區間皆為 20%–80%。2／5 秒對 Alpha-Beta 的全勝來自同一個開局，對 DDQN 則未重現固定預算的結果。全部 238 局有 163 種完整棋譜，75 局為重複棋譜的額外出現。各比較保留實際局數及去重數，同開局的交換先後手視為同一 cluster。[WDL 與區間](wdl.csv) · [完整棋譜去重](trajectory_counts.csv) · [對戰曲線](matches.png)

## 實際成本與預算配置

固定診斷含一次接續，從啟動到完成為 11 分 32 秒，對戰 43 分 05 秒，獨立 batch 1 決策複測約 40 秒。從正式固定診斷啟動到複測輸出歷時 55 分 57 秒，包含本輪稽核與 Notebook 實際執行，不包含程式開發、初次棋例生成及回歸測試。獨立 Ground Truth 比對另耗 7.0 秒。[固定診斷退出狀態](fixed_exit.json) · [對戰退出狀態](match_exit.json) · [單手複測退出狀態](serial_exit.json)

單局等時間 Enhanced 的 0.1／0.5／1／2／5 秒額度，實際非直接決策的模擬數中位數為 53／262／537／1,035／2,519，實際耗時中位數為 0.101／0.501／1.001／2.002／5.004 秒。1 秒時 Alpha-Beta 搜尋的節點數中位數約 5,165。797 手中有 182 手為零模擬直接決策。所有對戰均無 fallback。採合作式截止後，Enhanced 最大超額 5.52 ms、Alpha-Beta 1.67 ms、C2 66.45 ms。DDQN 的原生決策中位數約 1.6–1.8 ms。[完整逐手成本](decisions.csv) · [耗時與深度統計](efficiency.csv)

暖機後，2,400 局模型在同一安靜局面與一個 5-ply 題的 batch 1 複測中，Enhanced 於 128／512／1,024／4,096 耗時分別為 0.261–0.273／0.424–0.484／0.772–0.865／2.060–2.841 秒。Pure 對應為 0.286–0.295／0.965–1.143／1.969–2.032／6.340–7.258 秒。4,096 時 Pure 需要 3,166–3,504 次 neural evaluations，Enhanced 為 777–1,144。此處推論次數的縮減轉化為實際延遲效益。單手 batch 1 的倍數受局面與 early return 影響，不能直接估計 batch 20 Self-Play 的訓練成本。[單手成本原始資料](single_board_cost.csv)

## 研究判斷

- **128 是否限制棋力**。128 已能戰勝同模型 Raw，但強對手配對顯示 2,048 還有實質增益。這個限制在對戰比在固定題命中率更可見。4,096 沒有在共同篩選開局呈現一致增益，且小樣本不足以定位飽和點。2,400 局 checkpoint 是本輪高預算後續比較的首選。其他 checkpoint 的棋力並未在高預算對戰重複驗證。
- **Prior 與 Value**。Neural Prior 對首次找到正解和最後排名均有明確效益。Neural Value 在缺少 Neural Prior 的固定題條件下呈負向效果，有 Prior 時受到滿分上限限制，少量對戰也未支持移除 Value。Value 的負向效果目前限於特定搜尋與棋例條件。
- **Phase 5B.3**。暫緩高預算 Self-Play。有效增益出現在 2,048 次，但 512 次的篩選未改善對 DDQN 或 Alpha-Beta 的結果，且目前缺乏穩定的等時間強對手優勢。現有資料不足以為 512 或 1,024 次續訓選定預算。
- **Phase 6／7**。建議 Phase 6 保留 2,400 局 Enhanced PUCT 的 128／2,048 作參照，並比較同模型 Raw、DDQN、C2 和 Alpha-Beta。部署優先用 DDQN 當低延遲參照，長預算保留 Enhanced PUCT 與具戰術檢查的 Alpha-Beta 作候選。具 Neural Prior 的 Classical Search 值得獨立驗證。現有等時間結果不足以指定 Phase 7 最強核心。
