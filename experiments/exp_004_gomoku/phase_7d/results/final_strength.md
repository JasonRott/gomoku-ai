# Phase 7D 正式棋力結果

凍結配置為 **new-latest／S2／cuda-graph**。賽程預定 160 局、估計 4 小時 40 分 0 秒，每手 3 秒，batch 1。

**工作配置為 new-latest／S2／cuda-graph。** Checkpoint 權重檔 SHA-256 為 8e06518cc52d74393927cef6224ea177e64bdb2acd481e003be621b4d0ba8655。

Stochastic 對同權重原版的配對得分為 90.0%，條件 95% 區間為 80.0%–97.5%。新配置跨過預先指定的採用門檻。

## 樣本、耗時與驗證

| Cohort | 局數 | Seed blocks | 唯一棋譜 | D4 去重 | 黑勝／和／白勝 | 對局計時 |
| --- | --- | --- | --- | --- | --- | --- |
| Native | 24 | 12 | 23 | 23 | 13／0／11 | 0 小時 32 分 58 秒 |
| Stochastic | 112 | 56 | 68 | 68 | 79／0／33 | 2 小時 28 分 11 秒 |
| External | 24 | 12 | 21 | 21 | 13／0／11 | 0 小時 28 分 31 秒 |

正式對局累計 3 小時 29 分 41 秒，開發對局累計 0 小時 52 分 53 秒。全部 192 局完成獨立重播。正式對局共 5737 手，4 個權重檔通過 SHA-256。計時合計排除中斷空檔。

## 直接對戰

W／D／L 及得分以左欄策略為視角。區間依交換先後手的 seed block 重抽。External 只有我方開啟探索，Rapfi 全程原生。

| Cohort | 左欄 | 對手 | W／D／L | 執黑 W／D／L | 執白 W／D／L | Blocks | 唯一／D4 | 得分 | 95% 區間 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Native | latest-pv | new-latest | 0／0／4 | 0／0／2 | 0／0／2 | 2 | 3／3 | 0.0% | — |
| Native | new-latest | new-t31701 | 2／0／0 | 1／0／0 | 1／0／0 | 1 | 2／2 | 100.0% | — |
| Native | new-latest | t31701-p0 | 2／0／0 | 1／0／0 | 1／0／0 | 1 | 2／2 | 100.0% | — |
| Native | new-latest | rapfi | 0／0／4 | 0／0／2 | 0／0／2 | 2 | 4／4 | 0.0% | — |
| Native | ddqn-enhanced | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| Native | ab-inc | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| Stochastic | latest-pv | new-latest | 4／0／36 | 4／0／16 | 0／0／20 | 20 | 24／24 | 10.0% | 2.5%–20.0% |
| Stochastic | new-latest | new-t31701 | 22／0／18 | 20／0／0 | 2／0／18 | 20 | 13／13 | 55.0% | 50.0%–62.5% |
| Stochastic | new-latest | t31701-p0 | 19／0／1 | 10／0／0 | 9／0／1 | 10 | 19／19 | 95.0% | 85.0%–100.0% |
| Stochastic | initial-p0 | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| Stochastic | ddqn-enhanced | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| Stochastic | latest-tactical | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| Stochastic | ab-inc | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| Stochastic | neural-ab-p | new-latest | 0／0／2 | 0／0／1 | 0／0／1 | 1 | 2／2 | 0.0% | — |
| External | new-latest | rapfi | 1／0／19 | 1／0／9 | 0／0／10 | 10 | 17／17 | 5.0% | 0.0%–15.0% |

## 開局探索診斷

固定 t31701 的 P0／PV。各臂四局從空盤開始並交換先後手。小樣本用於描述敏感性。

| 開發條件 | P0 W／D／L | 唯一／D4 |
| --- | --- | --- |
| 雙方探索 | 2／0／2 | 4／4 |
| 雙方原生 | 0／0／4 | 4／4 |
| 僅 P0 探索 | 1／0／3 | 4／4 |
| 僅 PV 探索 | 1／0／3 | 4／4 |

## Relative Elo

三個 cohort 各自以 Enhanced DDQN 1M 定錨。條件式區間保留比較網路及固定初篩邊。Native 與稀疏配對可能只能給出描述性點估計。未重新評估策略保留 Historical Rating。

| Cohort | 策略 | Elo | 95% 區間 | 名次區間 | 分辨狀態 | 黑方效應 | Separation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Native | rapfi | 1955 | — | — | Unresolved | 106 | 有 |
| Native | new-latest | 1518 | — | — | Unresolved | 106 | 有 |
| Native | ab-inc | 1039 | — | — | Unresolved | 106 | 有 |
| Native | ddqn-enhanced | 1000 | — | — | Unresolved | 106 | 有 |
| Native | latest-pv | 796 | — | — | Unresolved | 106 | 有 |
| Stochastic | new-latest | 1793 | 1721–1921 | 1–1 | Conditional | 531 | 有 |
| Stochastic | latest-pv | 1020 | 786–1174 | 3–9 | Conditional | 531 | 有 |
| Stochastic | ddqn-enhanced | 1000 | — | — | Unresolved | 531 | 有 |
| Stochastic | ab-inc | 809 | — | — | Unresolved | 531 | 有 |
| External | rapfi | 1583 | 1583–1613 | 1–1 | Conditional | 185 | 有 |
| External | ddqn-enhanced | 1000 | — | — | Unresolved | 185 | 有 |
| External | new-latest | 994 | 704–1162 | 2–3 | Conditional | 185 | 有 |

移除單一固定邊會失去連通或策略覆蓋的情況為 Native 5 邊、Stochastic 5 邊。各榜原始表保留 ridge 敏感度、黑白勝率及排名區間。 [Native Elo](elo_native.csv) · [Stochastic Elo](elo_stochastic.csv) · [External Elo](elo_external.csv) · [Fixed-edge sensitivity](fixed_edge_sensitivity.csv)

## 決策成本

| Cohort | 策略 | 決策中位數 | Simulations 中位數 | Nodes 中位數 | 最大超時 | Fallbacks |
| --- | --- | --- | --- | --- | --- | --- |
| External | ddqn-enhanced | 2.5 ms | — | — | — | 0 |
| External | new-latest | 3006.8 ms | 4628 | — | 12.7 ms | 0 |
| External | rapfi | 2811.0 ms | — | 968500 | 96.2 ms | 0 |
| Native | ab-inc | 3001.9 ms | — | 100900 | 3.3 ms | 0 |
| Native | ddqn-enhanced | 2.6 ms | — | — | — | 0 |
| Native | latest-pv | 3004.5 ms | 1266 | — | 6.9 ms | 0 |
| Native | new-latest | 3006.1 ms | 3409 | — | 57.3 ms | 0 |
| Native | rapfi | 2756.0 ms | — | 790000 | 7.4 ms | 0 |
| Stochastic | ab-inc | 3001.9 ms | — | 115359 | 2.9 ms | 0 |
| Stochastic | ddqn-enhanced | 2.5 ms | — | — | — | 0 |
| Stochastic | latest-pv | 3003.9 ms | 1768 | — | 7.6 ms | 0 |
| Stochastic | latest-tactical | 2.6 ms | 0 | — | — | 0 |
| Stochastic | new-latest | 3006.3 ms | 4479 | — | 90.5 ms | 0 |

[全部直接對戰](matchups.csv) · [決策效率](decision_efficiency.csv) · [正式棋譜](formal/games.csv) · [逐手資料](formal/decisions.csv) · [工作配置](final_selection.json)
