# Phase 5 準備與單線 Pilot

**317,378 parameters** 的 `az_global_context_v1` 使用 64 channels、4 residual blocks、具 local/global context 的 225-logit Policy Head，以及 global average／max → 64-unit hidden → tanh scalar 的 Value Head。初始化 seed 5504，使用完整合法動作、Sequential PUCT 及跨局 leaf batch。 [架構與重跑設定](../../README.md)

## GPU Profiling 與搜尋預算

Windows 11、RTX 4070 SUPER、PyTorch 2.13.0+cu130。20 個分離的凍結網路對局各最多取 5 手、128 simulations／手。以相同初始化模型重複量測。

| Inference batch 上限 | Simulations/s | Neural evals/s | 有效 batch | Positions/s | Peak allocated MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 323 | 321 | 1.00 | 2.52 | 9.8 |
| 8 | 1,690 | 1,678 | 8.00 | 13.20 | 12.0 |
| 16 | 2,577 | 2,559 | 15.99 | 20.13 | 14.7 |
| 20 | **2,816** | **2,796** | 19.31 | **22.00** | 16.0 |

Batch 20 約為 Batch 1 的 **8.7 倍**。重測 4.46 秒中，CPU tree bookkeeping 2.20 秒、輸入整理 0.20 秒、GPU forward 1.30 秒、transfer 0.70 秒。NVIDIA CLI 的整卡取樣平均為 4.75%（4 筆），會受 Windows 量測粒度影響。完整 self-play 有不同局長，最後一輪實際 throughput 約 1,433 simulations/s、11.2 positions/s，有效 batch 約 6.5。短探針的吞吐量不能直接代替完整對局成本。[預選量測](batch_selection.csv) · [正式重測](batch.csv)

| Frozen 模型 | Simulations | 中位時間 | 中位根覆蓋率 | 中位 visit entropy | 戰術命中 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始化 | 64 | 0.195 s | 29.4% | 4.159 | 1/4 |
| 初始化 | 128 | 0.387 s | 58.9% | 4.852 | 1/4 |
| 初始化 | 256 | 0.762 s | 100% | 5.183 | 2/4 |
| Pilot | 64 | 0.194 s | 29.3% | 4.159 | 2/4 |
| Pilot | 128 | 0.385 s | 58.6% | 4.852 | 2/4 |
| Pilot | 256 | 0.756 s | 100% | 5.146 | 2/4 |

時間為六個固定局面的單局 batch-1 中位數。戰術樣本各含兩個立即勝和兩個唯一防守。Prior entropy 中位數由 5.380 微降至 5.379。Raw Policy 命中由 0/4 增至 1/4。Pilot PUCT 在三個預算均找出兩個立即勝，兩個必要防守皆漏掉。128 次下兩個防守動作各訪一次，visit/Q 排名為第 122 和第 102。256 已走遍根候選，仍沒有改善此組的防守。選擇 **128 simulations／手**保留較大的根探索，同時限制相較 64 的成本；此處呈現的是搜尋覆蓋和量測取捨。[逐決策 priors、visits、Q 與深度](frozen_search.csv)

## 100 局 Pilot

![訓練損失與 Replay 存量](learning_curves.png)

同一條訓練線先執行 80 局，31 次更新低於診斷門檻 40，從 SHA-256 驗證的 checkpoint 延長一輪至 100 局。共 **3,686 positions、51 次梯度更新、3 個更新後 network versions**。在第 3 輪跨 warm-up，2,214−2,048＝166 筆開始累積 credit。最終共有 1,638 筆 eligible positions，實際 replay ratio 為 **7.97**，若以全部生成資料為分母則為 **3.54**。FIFO 存量 3,686，淘汰 0 筆，實測只使用容量約 37%。最後一輪抽樣 age 中位數為 1,879，p90 約 3,314 positions。

| Stage A 初始 family | 局數 | 產生 positions |
| --- | ---: | ---: |
| Empty | 29 | 1,621 |
| General | 39 | 1,058 |
| Tactical | 32 | 1,007 |

General 的來源局數為 Random 10、Tactical 16、Pattern Heuristic 13。Tactical 包含防守三連 9、進攻三連 8、進攻間斷三連 7、防守間斷四連 7、立即勝四連 1。由首次有更新到最後一輪，平均 Policy CE **5.251→5.242**、Value MSE **1.003→0.994**、L2 penalty **0.0236→0.0228**。變化偏小，價值模型早期誤差仍接近 1。

10 局交換先後手、每手 128 次的 Pilot PUCT：對 Random **2–0–0**，對初始化 PUCT 與 Tactical-filtered MCTS 各 **1–0–1**，對 Tactical 與 Pattern Heuristic 各 **0–0–2**。每個對手只測一個開局，無法建立穩定棋力改善。[訓練逐輪](training.jsonl) · [自我對局](games.jsonl) · [評估棋譜](evaluation_games.csv) · [WDL](evaluation_wdl.csv)

## 正式成本與建議

100 局的 active time 為 **279.1 秒**，其中 self-play 272.9 秒、更新 2.31 秒。計入本機 checkpoint 寫入與核對約 **281 秒**，兩次程序啟動到最終保存共約 5 分鐘。Pilot peak allocated 約 **259 MiB**。以下推估維持 128 simulations、同一硬體及 batch 20。

| 正式局數 | Stage A 直接放大 | 加權正式 curriculum |
| ---: | ---: | ---: |
| 1,000 | 0.78 小時 | 1.00 小時 |
| 5,000 | 3.91 小時 | 5.00 小時 |
| 10,000 | 7.82 小時 | 10.01 小時 |

加權估算用正式各階段合計的 Empty／General／Tactical 比重 67／21／12%，由 Pilot 各 family 的平均手數估計 positions，套用每 position 74.0 ms 自我對局、每次更新 45.4 ms，以及實測的準備和存檔耗時。正式模型棋風、局長和 batch 尾端的分布可能不同，這是條件式工時估算。[估算明細](cost_projection.csv)

建議正式第一個預算為 **1,000 局、128 simulations、Batch 20**，保留每 20 局 checkpoint，於 100／300／600／1,000 局比對固定合法棋例、必要防守排名、replay age、value 校準和獨立對局。300／600 局也對應 curriculum 轉換。5,000／10,000 局視 1,000 局的資料分布、泛化及成本重估。本次只做 Stage A Pilot。
