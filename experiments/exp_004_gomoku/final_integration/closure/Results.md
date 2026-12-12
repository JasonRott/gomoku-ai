# EXP-004 Closure · S2／S3 補充結果

**Demo Standard 採用 latest DDQN S3、CUDA Graph、3 秒／手、batch 1。** 採用依據是預先指定的工程門檻。S3 在 Stochastic 的配對得分為 52.5%，條件 95% 區間為 50.0%–56.25%。區間下限未高於 50%，所以本批資料不足以支持棋力優越，也未證明等價或 Non-inferiority。Phase 7D 既有正式工作配置仍是該階段的 S2。

| Cohort | S3 勝／和／敗 | S3 執黑 | S3 執白 | Seed blocks | 不同棋譜／D4 去重 | S3 得分 |
| --- | --- | --- | --- | ---: | --- | ---: |
| Native | 1／1／2 | 1／0／1 | 0／1／1 | 2 | 4／4 | 37.5% |
| Stochastic | 20／2／18 | 19／0／1 | 1／2／17 | 20 | 36／36 | 52.5% |

Stochastic 的 40 局有 36 局由黑方獲勝。Bootstrap 以交換先後手的 seed block 為單位，Native 只有兩組 block。兩組證據均限於同權重、空盤、各自的開局設定與 3 秒預算。此處沒有跨 cohort 合併或估計新的 Elo。[配對結果](results/matchups.csv) · [凍結配置](results/plan.json)

## VCF 與計算成本

- S3 在 1,154 次 Root VCF 中取得 67 張直接勝著證書，成功率 5.8%。Native 為 4／157，Stochastic 為 63／997。
- Unknown VCF p95 為 Native 21.7 ms、Stochastic 15.9 ms。S3 最大單手超額為 57.9 ms，低於採用門檻 150 ms。S2 與 S3 均無 fallback。
- 18 個實戰唯讀快照在固定 512 simulations 與 3 秒兩種條件均為 S2 證明 13 個、S3 證明 14 個。S3 多證明一個局面，沒有流失 S2 已有的證明。兩者皆未證的 3 秒快照，S3／S2 Neural Evaluations 配對中位比率為 99.85%。[快照、差異與證書](results/snapshots_v2.json)
- 44 局共 2,759 手、138 份逐手證書，含 67 份 Root VCF。每局按獨立棋規重播，每張證書另行驗證。對局耗時合計 1 小時 48 分 2 秒，另執行逐局稽核、快照和相容性驗證。[逐手資料](results/games/decisions.csv) · [完整棋譜](results/games/games.csv) · [搜尋成本](results/telemetry.csv)

權重為 `tmp/exp004_phase7/formal/latest.model.pt`，architecture 為 `global_context_v1`，SHA-256 為 `8e06518cc52d74393927cef6224ea177e64bdb2acd481e003be621b4d0ba8655`。Demo 的 Instant 仍為 latest Raw + Tactical。Fast／Standard／Strong／Expert 使用 S3 各自的時間設定，只有這次補充對戰的 3 秒條件可直接引用本表。外部棋力仍採 Phase 7D 獨立 Rapfi 資料。[正式選擇紀錄](results/selection.json) · [驗證與部署候選](Validation.md)
