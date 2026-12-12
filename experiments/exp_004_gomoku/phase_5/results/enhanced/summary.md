# EXP-004 Phase 5 · Enhanced AlphaZero

從獨立初始化開始，比較整套 Enhanced Framework 與原 4,000 局純 self-play。Enhanced 同時採用 Expert Warm-start、Root／All-tree Exact Tactical Filtering、Radius 2、Root Pattern Guidance 與保留非空起始局面的 curriculum。本次只有一條正式訓練軌跡，評估結果可比較整套方法。元件各自貢獻仍需受控實驗。[規格及重跑方式](../../enhanced/README.md) · [Original 4,000 局](../formal_4000/summary.md)

## Expert Warm-start 與 Pilot

來自兩類 teacher 的 10,000 個訓練棋面各半，另以 600 個獨立棋面驗證。兩個 split 共 10,600 個 D4 去重局面，均排除正式固定棋例、配對開局和 Value holdout。各 teacher 的訓練 split 有 500 例立即勝、500 例唯一必要防守、4,000 例一般局面。一般局面的平均 target entropy 為 DDQN 3.65、Pattern 2.45 nats。

| 驗證集 | 棋例 | 初始化 top-1 | 500 次 Policy-only 更新後 |
| --- | ---: | ---: | ---: |
| 全部 | 600 | 6.5% | 50.3% |
| 一般局面 | 480 | 6.0% | 37.9% |
| 立即勝 | 60 | 8.3% | 100% |
| 唯一必要防守 | 60 | 8.3% | 100% |

Top-1 以 teacher 最大 target 質量的集合計分。精確戰術只在正解集合給質量。整體驗證 CE 由 5.315 降至 3.230。資料生成、teacher 評分與獨立驗證合計 68.74 秒，500 次更新 6.16 秒，Expert launcher wall-clock 89.39 秒。更新後 Value Head 的權重逐張量核對不變。Shared Backbone 有更新，因此 Pretrained Value 輸出仍可能改變。

獨立 Pilot 延長至 180 局才跨過 warm-up，產生 2,081 個 positions、187,520 次模擬及一次 gradient update。最後一輪真正啟動搜尋的 Root 平均 90.01 個候選，Dirichlet noise 的平均 total variation 為 0.218。正式線重新從同一 Pretrained weights 以新 optimizer、空 replay 及獨立 seed 啟動。[Expert 設定與驗證](expert_config.json) · [資料分層](expert_distribution.csv) · [Pilot 稽核](pilot_audit.json)

## 正式訓練與資料診斷

| Checkpoint | Positions | Self-play updates | Simulations | 該輪 Policy CE | 該輪 Value MSE |
| --: | --: | --: | --: | --: | --: |
| 1,000 | 9,504 | 233 | 852,736 | 2.884 | 0.827 |
| 1,200 | 11,593 | 298 | 1,038,464 | 2.795 | 0.804 |
| 2,400 | 26,256 | 756 | 2,449,280 | 2.406 | 0.609 |
| 4,000 | 46,581 | 1,391 | 4,488,320 | 2.123 | 0.373 |

35,065 個一般局面執行搜尋。餘下 11,516 次 Root 決策為 4,000 次立即勝、3,748 次唯一必要防守及 3,768 次多重威脅。直接決策全部記錄零模擬。8.09% 的樣本遮蔽 Policy Loss，16.68% 使用精確 Value，其餘 Value 來自真實終局。搜尋內共回傳 713,676 次 exact leaves，建立 124,922 個 singleton defense nodes。規則強制的實戰命中率是整合驗證，網路學習另由 Raw／Pure 評估判讀。

FIFO 終值 10,000 筆，淘汰 36,581 筆，累計 replay ratio 7.9962。最終輪抽樣 age 中位數 4,906、p90 9,035 positions。最終 replay 含 7,833 個搜尋、802 個立即勝、594 個唯一防守和 771 個多重威脅 targets。該輪一般搜尋與唯一防守的 Value MSE 分別為 0.405、0.545，立即勝與多重威脅的 exact target MSE 分別為 0.088、0.191。各來源難度、條件與局勢分布不同。

| Stage | Empty／General／Tactical 局數 | 全部開局黑–和–白 | 空盤黑–和–白 | 平均局長 |
| --- | ---: | ---: | ---: | ---: |
| A | 365／492／343 | 720–0–480 | 252–0–113 | 20.13 |
| B | 715／289／196 | 807–0–393 | 545–0–170 | 18.22 |
| C | 1,288／144／168 | 1,242–0–358 | 1,070–0–218 | 15.63 |

Stage C 空盤黑方勝率為 83.1%，低於 Original 最後 1,000 局的 97.5%。Enhanced 內部的空盤黑勝率仍由 Stage A 的 69.0% 逐步升至 83.1%，先手優勢仍大。正式 4,000 局有 3,755 份不同棋譜。起始分布、過程造訪與終局長度都會受到整套訓練改動影響。[逐輪診斷與分源 loss](training.jsonl) · [獨立自我對弈稽核](selfplay_audit.json) · [按 family 分層](training_by_family.csv) · [學習曲線](learning_curves.png)

## 固定戰術與 Value

每格戰術數字為立即勝／唯一防守，分母為 8／7。網路的一般能力以不加人工戰術規則的 Raw 與 Pure PUCT 計分。Enhanced PUCT 的滿分同時出現在未訓練模型，符合規則保證。

| Checkpoint | Raw | Pure PUCT-128 | Enhanced PUCT-128 | Exact tactical MSE | Frozen outcome MSE |
| --- | --: | --: | --: | --: | --: |
| Random Init | 0／1 | 4／0 | 8／7 | 1.030 | 1.046 |
| Pretrained | 8／4 | 8／5 | 8／7 | 1.526 | 1.803 |
| 1,000 | 8／5 | 8／6 | 8／7 | 0.668 | 0.830 |
| 2,400 | 8／5 | 8／6 | 8／7 | 0.485 | 0.659 |
| 3,000 | 8／6 | 8／7 | 8／7 | 0.742 | 0.774 |
| 4,000 | 8／5 | 8／6 | 8／7 | 0.698 | 0.826 |
| Original 4,000 | 0／0 | 2／0 | — | 1.055 | 1.383 |

Warm-start 後的 Raw 在共同固定集已命中 8／8 立即勝、4／7 唯一防守，顯示 Expert 分布的效果可轉移到獨立棋例。正式 self-play 後維持 8／8，最終改善為 5／7 防守。Pure PUCT 額外找到一個必要防守，說明搜尋提供局部 Policy Improvement。Raw 及 Pure 的防守最佳點在 3,000 局，沒有穩定逐輪上升。4,000 局的 Raw prior entropy 中位數為 1.074 nats，Pure PUCT root coverage 中位數為 4.0%。集中搜尋與固定戰術成功可同時出現。

Pretrained Value 的輸出劣於獨立初始化，符合 Policy-only 更新仍改動 shared features 的情況。正式訓練後兩組 Value MSE 均下降，2,400 局優於 4,000 局。最終結果優於 Original 4,000 局與依 Enhanced 最後 1,000 局訓練資料估出的 color-only baseline（1.368／1.449），仍高於 Original 1,000 局的 0.427／0.712。最後 checkpoint 的 frozen outcome early／middle／late MSE 為 0.947／0.436／1.005，分別只有 27／12／8 例。Frozen outcome 使用各自指定凍結對手策略的終局回報，exact tactical 評估則只有已由棋規判定的 ±1。Value 進步有外部驗證，但仍有非單調與局勢分布限制。[固定評估明細](fixed.csv) · [原始對照](original_fixed.csv) · [Value 分層及 bias](value_summary.csv) · [學習曲線](fixed_evaluation.png)

## 配對棋力

各格是三個既定開局交換先後手的勝–和–敗。Enhanced、Original PUCT 與 C2 共享每手 128 simulations 上限，整合策略可直接處理的局面使用零模擬。

| Enhanced checkpoint | Random | Tactical | Pattern | C2 | Original 1,000 | Original 4,000 | Enhanced DDQN 1M |
| --- | --: | --: | --: | --: | --: | --: | --: |
| Pretrained | 6–0–0 | 6–0–0 | 3–0–3 | 6–0–0 | 6–0–0 | 6–0–0 | 3–0–3 |
| 1,000 | 6–0–0 | 6–0–0 | 3–0–3 | 6–0–0 | 6–0–0 | 6–0–0 | 1–0–5 |
| 2,400 | 6–0–0 | 6–0–0 | 3–0–3 | 6–0–0 | 6–0–0 | 6–0–0 | 2–0–4 |
| 4,000 | 6–0–0 | 6–0–0 | 2–0–4 | 6–0–0 | 6–0–0 | 6–0–0 | 1–0–5 |

所有對戰均關閉 Pattern Guidance。第 2,401 局起，訓練也不再使用指導。對兩個 Original、C2、Tactical 及 Random 的觀察優勢保持，對 Pattern 和 DDQN 未維持同樣成績。最終模型的三種模式在相同兩個開局對 Original 4,000、Random 均為 4–0–0。對 Pattern，Raw 為 0–0–4，Pure PUCT 與 Enhanced PUCT 各為 1–0–3。與六局表相比，這三種模式的比較限定相同開局子集。[WDL](wdl.csv) · [依開局分層](wdl_by_opening.csv) · [逐局棋譜](games.csv)

等時間組執行每手 0.25 秒的搜尋時間上限，按實際決策耗時記錄。最終 Enhanced 對 Original 4,000、C2 各以 4–0–0 結束。Enhanced 的 37 手中有 8 手直接落子。對 Original 的四局中，Enhanced 決策總時間為 3.24 秒，Original 為 3.77 秒。對 C2 的四局中，Enhanced 為 3.77 秒，C2 為 3.26 秒。配對證據只覆蓋兩種開局，含單次 inference 所致的少許時間超額。[逐手時間、實際模擬及直接落子](decisions.csv) · [決策效率](decision_efficiency.csv)

## 成本與限制

正式有效訓練 **29 分 47 秒**，launcher wall-clock **31 分 38 秒**。獨立 Pilot 有效時間 84.35 秒，加上 Expert 生產與更新的 launcher 89.39 秒。正式評估耗時 **2 分 09 秒**，從 Expert 啟動到評估結束 **41 分 20 秒**，含工程驗證及各階段銜接。完成後的獨立 resume 探針用 14.97 秒確認沒有增加新局。

正式 self-play 約 27.11 positions/s、2,612 simulations/s，平均有效 batch 為 7.59。GPU forward 709.2 秒、CPU bookkeeping 678.4 秒、transfer 225.9 秒、Pattern Guidance 23.62 秒。PyTorch peak allocated 約 259.3 MiB，逐輪 GPU utilization 中位數 6.5%。第 2,401 局起，實測 Pattern Guidance 時間為 0。最終固定棋例中，真正啟動 Enhanced 搜尋的根候選中位數為 89.5，Pure PUCT 的完整合法候選中位數為 216。最終 Pure 在 64、128、256 次三組都命中 8／8 立即勝、6／7 防守。

Original 的 4,000 局使用 117,650 個 positions、15,059,200 次 simulations 及 3,612 次 updates。Enhanced 的正式 self-play 使用 46,581 個 positions、4,488,320 次 simulations、1,391 次 updates，另有 Expert 10,000 筆標註與 500 次更新。局面分布、訓練標籤、模擬終止原因及 teacher 資訊均不同，這些計數描述實際成本。整合方法在本次預算下內化了基礎勝防，對較強的 Pattern 與 Enhanced DDQN 仍有缺口。勝率、較平衡的攻守和 Value 表現需要更多獨立 seeds、開局與後段棋面確認。[計時及退出記錄](run_config.json) · [運算診斷](training_diagnostics.png) · [驗證紀錄](validation.md)
