# EXP-004 Phase 5 · 1,000 局正式 AlphaZero

單一 RTX 4070 SUPER run 從獨立初始化開始，完成 1,000 局、33,190 個 positions、973 次 gradient updates，共 48 個更新過的 network versions。沿用 317,378 參數的 `az_global_context_v1`，每輪凍結模型 20 局，Full Legal PUCT 搜尋 128 次／手，跨局 inference batch 上限 20。正式預算與 curriculum 再現方式見 [實驗設計](../../Formal_1000.md)。

## 訓練與 Replay

| 累積局數 | Positions | Updates | Version | Replay occupancy | 累積 evictions | 該輪 Policy CE | 該輪 Value MSE |
| --: | --: | --: | --: | --: | --: | --: | --: |
| 0 | 0 | 0 | 0 | 0 | 0 | — | — |
| 100 | 3,686 | 51 | 3 | 3,686 | 0 | 5.242 | 0.994 |
| 300 | 9,583 | 235 | 13 | 9,583 | 0 | 5.151 | 0.821 |
| 600 | 20,795 | 585 | 28 | 10,000 | 10,795 | 4.938 | 0.833 |
| 1,000 | 33,190 | 973 | 48 | 10,000 | 23,190 | 3.685 | 0.282 |

Warm-up 於第 60 局所在輪越過 2,048。該輪的 2,214 個累積 positions 中只有新越過門檻的 166 個取得 credit，執行 5 次更新。最終 eligible positions 為 31,142，實際 replay ratio 為 7.9985，剩餘 credit 48／256。最終 buffer 完全由 Stage C 的資料組成，生成版本 30–47，抽到的 age 中位數／p90 為 5,094／8,970 positions。逐輪獨立重建 FIFO 與組成一致。淘汰依據是加入順序，早期被淘汰的樣本品質未逐筆評分。[Training JSONL](training.jsonl) · [Loss、updates、FIFO 與樣本 age](training_curves.png)

| Stage | Empty 局數／positions | General 局數／positions | Tactical 局數／positions | 黑勝／和／白勝 |
| --- | ---: | ---: | ---: | ---: |
| A | 84／3,864 | 127／3,301 | 89／2,418 | 163／0／137 |
| B | 182／8,533 | 81／1,748 | 37／931 | 197／0／103 |
| C | 400／12,395 | 0／0 | 0／0 | 365／0／35 |

| Self-play 局數區間 | 立即勝命中／機會 | 唯一防守命中／機會 | 多威脅中落於威脅點／機會 |
| --- | ---: | ---: | ---: |
| 1–100 | 100／335 | 1／233 | 1／63 |
| 101–300 | 200／1,072 | 11／576 | 7／469 |
| 301–600 | 300／2,351 | 8／765 | 43／1,535 |
| 601–1,000 | 400／2,518 | 0／166 | 108／2,323 |

Stage C 的平均局長由空棋盤計為 31.0 手，黑方勝局占 91.25%。如以己方立即勝優先分類，Stage C 仍有 166 個唯一必要防守機會，全部漏防。這些是訓練各期實際造訪的局面。棋手、開局分布和威脅組成都隨訓練改變，跨區間變化不能當作同一固定棋例上的能力差。[逐局獨立重播統計](selfplay_tactics.csv) · [依區間、Stage、Version 分層](selfplay_tactics_intervals.csv) · [Curriculum 與訓練成本](curriculum_cost.png)

## 固定戰術、搜尋和 Value

| Checkpoint | 立即勝 Raw／PUCT-128（8 例） | 唯一必要防守 Raw／PUCT-128（7 例） | Exact tactical MSE | Frozen outcome MSE |
| --: | --: | --: | --: | --: |
| 0 | 2／6 | 0／0 | 0.982 | 0.996 |
| 100 | 2／8 | 1／0 | 0.970 | 0.970 |
| 300 | 2／4 | 0／0 | 0.684 | 0.823 |
| 600 | 2／5 | 0／0 | 0.663 | 0.872 |
| 1,000 | 0／3 | 0／0 | 0.427 | 0.712 |

最終模型的 PUCT-128 挽回 3 個 Raw Policy 漏掉的立即勝，仍落後初始化 PUCT-128 的 6／8。固定局面迴歸支持早期進步後戰術退化的觀察。最終 PUCT 的 64／128／256 分別命中 1／3／3 個立即勝，唯一必要防守皆為 0／7。在兩個代表局面增加到 1,024 次，只命中 `white_horizontal_gap_block`。這組 1,024 結果僅涵蓋兩例。[455 筆固定搜尋](fixed.csv) · [各預算彙總](fixed_summary.csv) · [命中率與排名圖](tactics_search.png)

| Pilot 防守例 | Prior rank，0 → 100 → 300 → 600 → 1,000 | Visits then Q rank，PUCT-128，同一順序 | 最終 visits／Q |
| --- | --- | --- | ---: |
| `unique_block` | 211 → 26 → 48 → 59 → 58 | 129 → 122 → 71 → 124 → 73 | 1／−0.942 |
| `white_horizontal_gap_block` | 217 → 19 → 28 → 30 → 44 | 129 → 102 → 40 → 31 → 26 | 1／−0.848 |

兩個必要防守點在最終 checkpoint 的 prior 都高於初始化，分別為 0.812% 和 0.839%。兩點仍只分到 1 次搜尋。表中的搜尋名次以 Visits 再以 Q 排序，便於沿用 Pilot 診斷。真實落子取最大 Visits，平手以 seed 均勻選擇。`visit_rank` 和實際選擇皆可回查。[兩個防守例的分數](defense_ranks.csv)

29 個固定局面中，128 次搜尋的 median prior entropy 由 5.375 降至 5.052 nats，visit entropy 由 4.852 降至 1.680。Root coverage 由 59.0% 降至 4.6%，revisits 由 0 增至 118，mean simulation depth 的中位數由 1.00 增至 1.85，前五大 Visits 合計中位數由 5 增至 114。先驗與備份值共同參與 PUCT，這條訓練軌跡無法單獨歸因給其中一項。搜尋集中且稍深，同時漏掉更多立即戰術。[Root 診斷](fixed_summary.csv)

12 個可精確判定的 Value 棋例包含 8 個立即必勝和 4 個多威脅必敗。最終 MSE 改善至 0.427，signed bias 仍為 −0.246。另由固定策略配對的 20 局取得 47 個共用 value positions，最終 MSE 為 0.712，bias 為 −0.188。依棋局階段的 MSE 分別為 early 0.633（27 例）、middle 0.698（12 例）、late 0.999（8 例），尤其缺乏後段估值證據。後一組 target 是指定 frozen policies 所達到的 signed outcome。樣本在同局內相關，且 MSE 和 calibration 都受這批有限的策略及開局分布影響。和棋按 0 評分，本批資料無和棋。[Value 明細](value.csv) · [分層結果](value_summary.csv) · [Calibration bins](calibration.csv) · [Value 圖](value_calibration.png)

## 配對棋力

每格為同三個合法開局、對應固定 seeds 且交換先後手的勝–和–敗。各 checkpoint 使用 128-simulation PUCT。

| Checkpoint | Random | Tactical | Pattern Heuristic | C2 Tactical-filtered MCTS |
| --: | --: | --: | --: | --: |
| 0 | 4–0–2 | 0–0–6 | 0–0–6 | 3–0–3 |
| 100 | 6–0–0 | 1–0–5 | 0–0–6 | 2–0–4 |
| 300 | 6–0–0 | 2–0–4 | 0–0–6 | 3–0–3 |
| 600 | 6–0–0 | 2–0–4 | 0–0–6 | 1–0–5 |
| 1,000 | 6–0–0 | 1–0–5 | 0–0–6 | 1–0–5 |

1,000 局 checkpoint 直接對 0／100／300／600 局分別為 4–0–2、5–0–1、3–0–3、4–0–2。最終 Raw Policy 對 Random 為 5–0–1，對 Pattern Heuristic 為 0–0–6。對 Random 與早期 checkpoint 出現局部改善。對 Tactical、Pattern Heuristic 與 C2 的學習曲線沒有一致進步。每個對手只有三組交換先後手的配對，而且只做了一條訓練軌跡。結果屬 Pilot Evidence，區間及開局外的泛化仍待驗證。[WDL](wdl.csv) · [WDL 依開局分層](wdl_by_opening.csv) · [156 局棋譜](games.csv) · [逐手決策](decisions.csv) · [棋力曲線](checkpoint_progress.png)

## 運算成本

已提交訓練輪次合計 27 分 40 秒，其中 self-play 27 分 04 秒，gradient updates 19.56 秒。RTX 4070 SUPER 上共完成 4,248,320 次搜尋、20.44 positions/s、2,616 simulations/s，421,584 次 forward 呼叫的平均有效 batch 為 9.87。Self-play 計時分項包含 GPU forward 700.7 秒、CPU tree bookkeeping 547.4 秒、transfer 272.1 秒、encode 48.2 秒。PyTorch 峰值 allocated 為 259.3 MiB。逐輪 GPU utilization 平均值的中位數為 8.35%，採用訓練程式的 `nvidia-smi` 取樣。[逐輪成本](training.jsonl) · [各 Stage 吞吐量](training_efficiency_by_stage.csv)

1,000 局 checkpoint 在六個既有代表局面逐盤計時，64／128／256 次搜尋的 median 為 0.139／0.243／0.486 秒／手。1,024 次在兩個防守案例的中位數為 1.792 秒／手。批次對戰逐手耗時另包含等待同組其他搜尋的時間。[固定局面計時](fixed.csv) · [逐手成本](decisions.csv) · [Decision cost 圖](checkpoint_progress.png)

Stage C 實測約 1.14 秒／局，每 20 局輪次約 0.76–1.66 秒／局。若未來沿用相同設定，追加 500 局的點估計約 9.5 分鐘。從 1,000 延長至 5,000／10,000 的追加訓練點估計約 76／171 分鐘，依本次 Stage C 的短期輪次波動約為 50–111／113–249 分鐘。估算以局長和硬體負載維持相近為條件，額外 checkpoint I/O、評估、停機時間另計。

從成功啟動至正式訓練退出為 1 小時 2 分 38 秒，含一次程序中斷、約 33 分鐘未執行，以及第 17 輪重做。完成時的恢復探針耗時 14.42 秒，新增 0 局。所有已記錄的 checkpoint 寫入並驗證累計 25.0 秒。Frozen 評估耗時 2 分 59 秒，自啟動至評估完成共 1 小時 5 分 52 秒。[Launcher 與評估計時](training_config.json) · [恢復驗證](validation.md)

## 是否追加預算

1,000 局的證據支持保留 128 simulations 作為下一次可比診斷的預算。64 次的立即勝更少，256 次在最終模型沒有增加固定戰術命中率。Value 確有學習進展，但後期局面的估值誤差與漏防依舊未解。資料不足以把棋力瓶頸單獨歸因於 Value，因為兩個必要防守的 prior 仍不到 1%，搜尋也很少訪問它們。

目前不建議直接追加到 5,000 或 10,000 局。若另行授權續訓，可先追加 500 局 Stage C，保持 300／600 局邊界及既有超參數。用同一批固定棋例與配對逐場比較，等必要防守、立即勝、後段 Value 或對 Tactical／C2 的結果出現一致改善，再決定是否加大預算。1,000 局 checkpoint 以 [完整 SHA-256 manifest](checkpoint_manifest.json) 識別，模型檔保存在執行端。
