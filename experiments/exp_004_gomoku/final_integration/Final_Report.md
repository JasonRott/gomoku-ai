# EXP-004 Final Research Report

## 研究問題與模型

在 15×15 Freestyle Gomoku 中，黑先，每次在空交叉點放一子，五連或長連獲勝，填滿且無勝者為和。回報採當前玩家視角，z ∈ {−1, 0, 1}，折扣率 γ=1。重點比較單手即時決策、搜尋規劃、增加計算時間的邊際效益，以及搜尋產生的學習訊號與真實棋力。

用 `A(s)` 表示完整合法動作，`s′` 表示落子後換到對手的局面。一手 Negamax Double DQN 先以 online network 選 `a* = argmax_{a′∈A(s′)} Qθ(s′,a′)`。非終局 TD target 為 `clip(−Qtarget(s′,a*), −1, 1)`，終局直接取落子方的實際回報，使用 Huber Loss。PUCT 的樹內選擇最大化 `Q(s,a) + c·P(s,a)·√N(s)/(1+N(s,a))`，每次往父節點回傳時翻轉符號。Frozen DDQN prior 由候選上的 `softmax(Qθ/0.2)` 取得。PV 的未知非終局估值以完整合法動作的最大 Q 裁切至 [−1,1]，P0 將同類葉節點估為 0。

AlphaZero 的 policy target 是正規化根 visit counts，value target 依訓練規格取當前玩家視角的終局或精確戰術值。Phase 7 的 Hybrid 將有效 Policy Distillation Cross-Entropy 以係數 0.1 加入原 DDQN TD loss。一般局面只有搜尋實際遇到非零終局或精確戰術回報才啟用 distillation。實際棋力以條件對戰得分估計，勝為 1、和為 0.5、敗為 0。Neural Q、prior、visit distribution、mean search value 與證明值各有不同意義。

| 階段 | 研究方法與主要發現 |
| --- | --- |
| [1–2](../phase_2/results/search.csv) | 共用可逆棋盤與棋型定義。Classical Alpha-Beta 在深度、節點與時間上截斷；搜尋界限由 Negamax 對稱更新。 |
| [3](../phase_3/Final_Report.md) | 比較 Original 和 Global-context Enhanced DDQN。一步 Negamax Double DQN 由 online network 選下手，讀取 target network，將對手視角換成當前玩家視角。 |
| [4](../phase_4c/results/summary.md) | UCT 保留完整或幾何候選，Rollout 有 Uniform、Tactical 與 Pattern。Exact Tactical Filtering 可直接決定立即勝、唯一防守及多重威脅時的局部值。 |
| [5](../phase_5/results/enhanced/summary.md) | 以 normalized PUCT visits 及實際終局回報訓練 joint policy–value network。Enhanced 版本加入 Expert Warm-start、局部戰術標籤及暫時 guidance。 |
| [5B](../phase_5/results/search_effectiveness/summary.md) | Frozen 預算比較、正確／錯誤轉換及 Prior／Value 消融。有限深度證明明確區分已知強制勝防和 Unknown。 |
| [6](../phase_6/results/comparative/report.md) | Classical Alpha-Beta 與 Neural AB-P／PV 使用不同 move ordering 或 leaf evaluator；以共同開局分層比較。 |
| [7A–7B](../phase_7b/results/report.md) | Hybrid P0 將 DDQN Q 以 `softmax(Q/0.2)` 轉為 Radius 2 上的 prior。未知非終局葉採 0，真實終局與局部精確值優先。Phase 7 使用 TD Loss 加上 evidence-gated distillation，正式結果以 17 個凍結時間點評估。 |
| [7C](../phase_7c/Report.md) | 空盤 3 秒／手、batch 1，Native 與 Stochastic 拆分。已確認 Rapfi 索引順序問題的外部對局由 7D 稽核排除。 |
| [7D](../phase_7d/Report.md) | S1 加速 batch 1 推論，S2 加入獨立 solved-node 證明，S3 另外使用 bounded Root VCF。增量棋型加速 Classical Alpha-Beta。 |

## 正式結果的解讀

Phase 7B 的固定題 Raw 命中在約 1.03 小時達到 70／70。Latest Raw 在 20 個 Holdout 開局對初始 Raw 為 25 勝 15 敗。t31701 P0-512 對同模型 Raw + Tactical 為 24 勝 16 敗，對初始 P0 為 23 勝 17 敗，對 Enhanced AZ 2,400 Enhanced PUCT 為 33 勝 7 敗。這些是 Phase 7B 的 512-simulation 或原生決策 cohort。所有時間排行榜由新的統一賽程建立。

增加 simulations 曾降低 Root Value Error，同時讓 Top-1 在一些 5-ply 棋例由正確變為錯誤。Root Q、softmax prior、visit distribution、Neural Value 與觀察對局勝率必須分開看。R2 有較高 reuse hit rate，但 Phase 7B 的固定和等時間小組沒有穩定棋力或單局效率增益。正式訓練沒有純 TD 續訓控制組，因此無法從單軌結果識別 Policy Distillation 的個別因果效果。[Phase 7B 預算與對戰明細](../phase_7b/results/report.md)

## 統一 Tournament

5 秒 Strong 是主要排行榜。Fast 0.1 秒、Standard 1 秒及 Extended 30 秒各自估計。10 秒質測的一組強策略對局用時約 191 與 170 秒，研究者將整體評估限制在 3 小時，主榜據此採 5 秒及 15 種代表配置。每批維持 Enhanced DDQN 1M = 1,000。由開局叢集 bootstrap 呈現相鄰策略不確定性，Elo 與歷史各批次分開。只用同一比較網路的已完成結果。互動對局完全獨立。

| 交付 | 狀態 |
| --- | --- |
| Strategy Registry、版本清單、正式賽程及逐局恢復 | 已實作 |
| 0.1／1／10 秒代表性成本試跑 | 6 局完成；30 秒試跑在超過 9 分鐘時中斷未完成場次 |
| Fast／Standard／Strong／Extended 正式排名 | 已完成 56／56／106／4 局；另有 40 局 Fixed512 |
| Web 對局、策略比較、續演、研究資料視圖 | localhost 與既有私人 HTTPS 已從本機瀏覽器驗證；異機尚待驗收 |
| Desktop | 保留原入口 |
| Rapfi | 官方協定驗證及 12 局獨立外部對照完成。 |

### Strong 主榜與速度

| 配置 | 相對 Elo | 95% 開局叢集區間 | 勝／和／敗 | 決策時間中位 |
| --- | ---: | ---: | ---: | ---: |
| Phase 7 t31701 P0 | 1,249 | 1,137–1,500 | 26／0／22 | 5.005 秒 |
| Phase 7 latest P0 | 1,249 | 1,142–1,489 | 26／0／22 | 5.005 秒 |
| Phase 7 latest Raw + Tactical | 1,183 | 1,000–1,323 | 6／0／4 | 4.05 ms |
| Classical Alpha-Beta | 1,057 | 831–1,282 | 4／0／6 | 5.001 秒 |
| Enhanced DDQN 1M | 1,000（定錨） | — | 37／0／19 | 4.12 ms |

t31701 與 latest 的直接確認組以 20 個不同開局交換座位，共 40 局、38 份不同棋譜，t31701 以 21／0／19 結束。兩者的排名區間均跨第 1–3 名。叢集重抽中 t31701 高於 latest 的比率約 48%，不足以排列兩者，也不足以確定 latest Raw + Tactical 一定落後。當時採用 t31701 P0-512 規劃配置及 latest Raw + Tactical 快速配置。Strong 決賽入選受初篩影響，原始比較網路中未對打的策略保留未測標記。

Fast 的兩個 P0 候選同為約 1,184。Standard 的 latest P0 約 1,528，來自兩個開局共 4 局全勝，受正則化與小樣本影響。Extended 的兩個 P0 各以 1 勝 1 敗對 Enhanced DDQN 1M，只有一個共同開局，沒有可報的 ranking interval。Fixed512 中兩個 P0 各對共同基準 4 勝 4 敗，因此其比較保留在 Fixed512 cohort。各條件缺乏支持「時間增加一定更強」的證據。

Strong 的 t31701 與 latest P0 每手中位完成約 1,739／1,749 simulations。與兩者一起評估的 Alpha-Beta 中位約 10,144 nodes，完成迭代深度中位為 2；六手很早到達名義 depth guard 225。這是迭代深度欄位，與實際主變化路徑長度不同。兩個 P0 的最大實測超額約 13.4／8.3 ms。完整 262 局有 189 份不同棋譜與 4,622 筆逐手決策。5 秒主賽、Fixed512、Rapfi 與 Extended 的同一 launcher 窗口約 **1 小時 32 分**。較早的成本試跑另計。[排行榜](results/leaderboard.csv) · [WDL](results/wdl.csv) · [成本](results/efficiency.csv) · [棋譜](results/games.csv)

### Rapfi 獨立對照

下方保留早期外部歷史紀錄。這些結果採索引順序 BOARD，於 Phase 7D 後視為未驗證，排除於有效外部棋力結論。

Rapfi 官方 release `250615` 提供 Windows 建置、GPLv3 授權及預設 Piskvork/Gomocup 文字介面。已比對官方封裝的 SHA-256，固定 AVX2 執行檔、weights、config 和 hash。協定測試通過 `START 15`、Freestyle 長連及白方唯一防守。正式配置使用單執行緒、32 MiB hash 與原廠最大深度 99。受限版 Rapfi 與專案 Relative Elo 維持各自尺度。[官方專案](https://github.com/dotb1ue/rapfi) · [官方 releases](https://github.com/dotb1ue/rapfi/releases/tag/250615) · [本機驗證](pilot/provenance.json)

在 0.1 秒及 1 秒兩組、對三個專案配置，Rapfi 每組配對均 1 勝 1 敗。12 局全部由黑方獲勝，只有 6 份不同完整棋譜，且共用單一分散開局。在這個小樣本中先手和開局效應主導，無法據此估計與成熟引擎之間的棋力差距。Rapfi 自報中位約 10,000／39,000 nodes、主深度 18／26，節點數含引擎縮寫帶來的捨入。實際策略呼叫中位約 89.8／55.8 ms，最大超額約 147／141 ms。外部程序在首個有關棋面載入 NNUE 權重，超額保留在資料中。這是引擎 turn time 設定的對照，包含協定和冷載成本。[外部 WDL](results/rapfi_wdl.csv) · [成本統計](results/rapfi_efficiency.csv) · [引擎逐手自報](results/rapfi_reported_cost.csv) · [外部棋譜](results/rapfi_games.csv)

## 重現、限制與後續

使用 [Tournament 操作](README.md) 重跑。共用 [策略及模型來源](registry.py)、[Frozen Elo 與 bootstrap](ratings.py) 和既有 [Board／Snapshot](../core/board.py)。各階段已發布的研究程式、資料與 checkpoint 保留其原始結果。賽程記錄裝置、時間、simulations、nodes、已完成 depth、fallback 與 deadline 超額。可在 [整合 Notebook](Final_Integration.ipynb) 重讀現有 CSV。

20 個開局的交換座位改善測量，但開局數、單一訓練軌跡與硬體條件限制推廣。延遲與棋力比較還可由另一組獨立開局復驗。之後若需要把網路估值轉為指定策略的勝和敗機率，必須使用獨立對局和 draw-aware calibration。

## Phase 7D 與最終補充驗證

Phase 7D 的工作配置為 **latest S2、CUDA Graph、3 秒、batch 1**。固定 512 次搜尋的端到端中位加速為 3.23×，受測 20 組的固定工作量軌跡一致。增量棋型的 Classical Alpha-Beta 加速為 8.04×。latest S2 在正式 Stochastic 對同權重原版 PV 為 36 勝 4 敗，配對得分 90%，條件 95% 區間 80%–97.5%。這個結果專屬相同時間及探索設定。 [搜尋加速](../phase_7d/results/backend_summary.csv) · [棋力與分層](../phase_7d/results/final_strength.md)

若當前玩家存在使對手值為 −1 的合法子節點，該根節點已證為 +1。其他確定勝敗依完整合法回應或可獨立證明的唯一防守規則判定。證明與 mean Q 分開，有限搜尋或 VCF 走完仍無證明時回報 Unknown。部署前以獨立五連視窗及合法動作掃描檢查證書。

Phase 7D 以連續 BEGIN／TURN 修復 Rapfi 對接。正式空盤 3 秒對 Rapfi，latest S2 在 Native 為 0 勝 4 敗，單邊探索 External 為 1 勝 19 敗。這是凍結 250615 設定下的直接證據。Native、Stochastic、External 比較網路各自估計，受限的引擎參考不換算人類 Elo。 [協定稽核](../phase_7d/Report.md#rapfi-250615-協定稽核) · [正式配對資料](../phase_7d/results/matchups.csv)

最終補充驗證完成同權重 S2／S3 共 44 局，使用未出現在 7D 正式評估的 seeds。S3 在 Stochastic 為 20 勝 2 和 18 敗，配對得分 52.5%，條件 95% 區間 50.0%–56.25%。Native 為 1 勝 1 和 2 敗。S3 的 Root VCF 另取得 67 張經獨立驗證的直接勝著證書。18 個實戰快照多證明 1 個局面，兩者皆未證時的 3 秒 Neural Evaluations 中位比率為 99.85%。因此 Demo Standard 採 latest S3、CUDA Graph、3 秒／手。這是工程選擇，現有棋力證據未跨過優越或等價門檻。[最終補充結果](closure/Results.md) · [補充實驗](closure/Results.md)


The standalone demo bundles the same strategy implementations and evaluated result tables.
