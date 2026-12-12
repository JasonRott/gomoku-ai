# EXP-004 · Phase 7D Final Search Optimization and Playing Strength

## 設計

所有權重凍結。Phase 7D 使用同一 DDQN 得分正規化與 PV leaf value。S0 保留 Phase 7C PV。S1 依凍結權重、法定 Q 值、prior、value、根節點 visit distribution 與主要決策一致性選 backend。S2 保留 mean-return Q，同時儲存獨立證明。S3 在開始 PUCT 前依上限執行 root VCF，費用扣自同一個 3 秒 turn budget。

Proof outcome 以當前玩家為視角取 `−1／0／+1`，未證為 Unknown。若存在合法子節點已證對手必敗，當前節點為勝。完整合法子集合已證時，可取 `max_a(−V(child_a))`。唯一防守的壓縮證明另核實己方沒有立即勝、對方只有一個立即勝點、任何其他落子均保留該終局威脅。Radius 2 的不完整子集合無法單獨支持負或和。獨立 verifier 枚舉完整合法格與所有五連視窗，包括守方反殺以及可排除的非防守回應。

VCF 至多 800 個候選嘗試、9 plies，正式對局至多分配 0.3 秒。攻方每步須立即勝，或形成至少一個立即勝點且守方沒有一步反殺。遇到一個勝點時證其唯一防守後的續攻，兩個勝點則全體守方回應均無法一次消去兩威脅。搜尋淘汰與逾時回傳 Unknown。VCF 僅提供部分可證勝局面；安靜局面也可能另有更長強制攻法。

## Rapfi 250615 協定稽核

固定版 `getPosition` 以 BOARD 首筆黑白相對角色決定實際色彩，後續不交替的角色會被補入 PASS。這和 Freestyle 協定對棋子順序的描述不一致。Phase 7C 按棋盤索引傳送已落子格，因此 engine internal side、ply 和歷史花色可能偏離正式棋譜。[250615 Gomocup 原始碼](https://github.com/dotb1ue/rapfi/blob/250615/Rapfi/command/gomocup.cpp#L603-L672) · [Issue #39](https://github.com/dotb1ue/rapfi/issues/39) · [Gomoku AI protocol](https://plastovicka.github.io/protocl2en.htm)

| 歷史局面 | 索引 BOARD | 落子順序 BOARD | 以實際末手接 TURN |
| --- | --- | --- | --- |
| Game 53，6 plies | 7 internal plies，白走，+M17，落子 96 | 6 plies，黑走，+M15，落子 113 | +M15，113 |
| Game 53，10 plies | 14 internal plies，+M3，落子 78 | 10 plies，−M22，落子 78 | −M22，78 |
| Game 53，14 plies | 21 internal plies，白走，+M3，落子 107 | 14 plies，黑走，−M18，落子 107 | −M18，107 |
| Game 54，7 plies | 8 internal plies，黑走，+M9，落子 126 | 7 plies，白走，−481，落子 82 | −481，82 |
| Game 54，9 plies | 12 internal plies，黑走，+M3，落子 69 | 9 plies，白走，−M12，落子 69 | −M12，69 |
| Game 54，13 plies | 19 internal plies，+M5，落子 67 | 13 plies，−M8，落子 123 | −M8，123 |

動作數字以 repository 的 0-based row-major action 編號表示。差異具重現證據，包含 TRACEBOARD 的實際 ply／SideToMove 和搜尋動作／估值。對 Phase 7C 全部 22 局按固定版的 BOARD 語意逐手還原，共有 518 手會插入 PASS 或翻轉顏色，其中 403 手會讓引擎以另一方行棋。這 22 局全部標記為 Invalid for external strength，歷史檔案原樣保留。Final Integration 先前同類索引 BOARD 外部評估亦視為未驗證。

落子順序 BOARD 與 TURN 續接在長連、白方唯一防守與已證三手必勝棋例的動作相同。Phase 7D 正式空盤每局以新的引擎 instance 執行 BEGIN／TURN。Rapfi 保留核准的官方 250615 Windows AVX2、原生權重、預設 strength 100、單執行緒、32 MiB max memory、Freestyle、深度上限 99，並停用資料庫與座標轉換。表內 Mate Scores 保留為引擎估值，獨立規則驗證另外記錄。[原生強度設定](https://github.com/dotb1ue/rapfi/blob/250615/Rapfi/search/searchcommon.h#L140-L145) · [逐局歷史狀態](results/rapfi_history_status.csv) · [Protocol raw traces](results/rapfi.json)

## 開局探索稽核

Phase 7C 回查兩組同權重 P0／PV 的 40 局核心配對。P0 在 120 次前六手決策中有 47 次替換，PV 在同樣 120 次決策中有 25 次替換。這使 7C 的 PV／P0 勝率同時受到 leaf-value 設定和不同暴露量的開局擾動影響。D4 檢查等價於在整段落子前綴施加同一個旋轉／鏡射，並比較原首選與樣本選擇。戰術檢查由完整合法棋規判斷對手在下一個 3-ply horizon 是否取得強制勝利。歷史逐手資料未保存完整搜尋分數，抽樣重算的 prior、visits 和 Q 均明確標記新 seed 的診斷結果。

72 次替換中有 19 次僅屬 D4 等價變化。扣除後，P0 有 40 次真正變化，PV 有 13 次。兩組配對內共 25 種 D4 前六手序列，8 組重複前綴的分色勝負都相同。在全部替換中，獨立 3-ply 檢查沒有找到只由探索動作新引入的對手強制勝局。這個有限 horizon 仍留下中長期佈局擾動。

配對診斷固定 t31701 的 P0／PV，分別令雙方原生、僅 P0 探索、僅 PV 探索及雙方探索。每臂使用相同兩組 seed 並換色，各 4 局，供辨識方向與重複性。正式 Stochastic 與單邊探索的 External 分別估計，Native 另列。[歷史逐手變化](results/opening_audit.csv) · [D4 前綴與勝負](results/opening_prefixes.csv) · [配對診斷](results/development_matchups.csv)

四臂的四局棋譜各自皆不同。以 PV 為視角，雙方原生為 4 勝 0 敗，僅 P0 探索或僅 PV 探索均為 3 勝 1 敗，雙方探索為 2 勝 2 敗。本批診斷沒有重現「只有 P0 探索更不利於 P0」的方向，也無力分離 leaf value 與探索互動。正式 Stochastic 保留事先指定的前六手 Top-2，另以 Native 與 External 估計不同協定下的表現。

## 推論與端到端加速

兩個凍結 checkpoint 使用同一批自然早期、中期與戰術局面，另加空盤。固定量測包含 128、512 與 2,048 simulations。3 秒量測以未插樁的 batch 1 決策吞吐計算。下表的固定量延遲只統計有 neural evaluations 的 PV 決策。中位數與 p95 合併兩個模型與重複量測。

| Backend | 512 median | 512 p95 | 3 秒 simulations/s | 相對倍速 | 請求序列相同 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 CUDA | 1.474 s | 1.524 s | 342 | 1.00× | 20／20 |
| 移除兩個冗餘同步點 | 1.405 s | 1.462 s | 356 | 1.05× | 20／20 |
| CUDA 重用輸入／輸出 | 1.316 s | 1.376 s | 379 | 1.12× | 20／20 |
| CUDA Graph | 0.456 s | 0.495 s | 1,010 | **3.23×** | 20／20 |
| CPU batch 1 | 3.141 s | 3.204 s | 162 | 0.47× | 2／20 |

CUDA Graph 捕捉凍結網路的單次 forward，使用固定 tensor shape 並保留阻塞的結果回傳，以便主機讀取完整 Q。三個 CUDA 比較配置在本輪 20 個固定量核對點的法定 Q、prior、value、visit distribution 與決策皆一致。CPU 的最大法定 Q 差約 0.00167，最大 visit-distribution TV 為 0.0508，未達預先設定的數值一致性門檻。選定 CUDA Graph 作為 S1–S3 backend。[搜尋速度](results/backend_summary.csv) · [逐次量測](results/backend_runs.csv) · [一致性](results/backend_equivalence.csv) · [單次推論 microbenchmark](results/inference_micro.csv) · [P0 控制](results/p0_runs.csv)

暖機後單葉推論的中位延遲由原版約 2.37 ms 降到 CUDA Graph 約 0.55 ms，p95 由 2.49–2.56 ms 降到 0.60–0.61 ms。CPU batch 1 中位約 5.70 ms。原版 CUDA 的額外 allocated peak 為 467,456 bytes。Graph replay 中這個增量為 0，捕捉階段已配置 graph pool，因此這項量測只反映暖機後的增量。P0 同樣受益，512 次的中位數由 1.475 秒降到 0.441 秒，3 秒吞吐由 343 增至 1,110 simulations/s。模型與 tensor dtype 為 FP32，保留原 PyTorch 的 cuDNN TF32 執行設定。CPU 與 GPU 的差異在這個設定下量得，未歸因於特定浮點核心。[環境設定](results/runtime.json)

### Classical Alpha-Beta

增量版沿用 Phase 4B 的落子交線索引，只更新改變的 axes，unmake 恢復原本 cache。資料仍由 Phase 2 的 `analyze_line` 建構完整 threat、winning points 及 compound score。整段 make/unmake 後與全掃描 profile 完全一致。20 次各 512 和 2,048 nodes 的固定對照皆保留相同決策、估值、PV、nodes。

| 預算 | 原版中位數 | Incremental 中位數 |
| --- | ---: | ---: |
| 512 nodes | 248.5 ms | 40.0 ms |
| 2,048 nodes | 961.0 ms | 119.6 ms |
| 3 秒 nodes | 6,368 | 44,909 |
| 3 秒完成深度 | 3 | 4 |

固定 2,048 nodes 的中位速度提升 **8.04×**，3 秒 nodes 中位數提升約 **7.05×**。採增量版進入正式對照。固定工作量一致性與計算量提升分開驗證。[Classical raw benchmark](results/classical_runs.csv)

## 戰術消融與證明

保留 Phase 7B 的 93 題，新增 7 個診斷棋面，包含 9／11 plies 的 VCF 見證、守方反殺、雙威脅、安靜局面及已知五手必勝而 bounded VCF 找不到解的例子。首輪獨立檢查發現一個暫列為安靜的候選已有可證勝著，已在正式固定測試開始前改用無此情形的診斷棋面。

兩個 checkpoint 各在 512 simulations 與 3 秒進行 S0–S3 比較。四組 PV 在 70 道有標準動作答案的題目上全部答對，包含 19 道五手必勝和 6 道 Phase 7B 曾退化的題目。3 秒下，原 P0 在兩模型合計 38 次五手必勝判斷中答對 29 次，在 12 次既有退化題判斷中答對 3 次。固定題的 PV 正確率已飽和，新增證明的收益主要反映在證書及提前停搜。

| 配置 | 3 秒答對／標準答案，兩個模型 | 3 秒勝利根證書 | 歷史退化題答對 | 錯誤證明 |
| --- | ---: | ---: | ---: | ---: |
| S0 原版 PV | 140／140 | 0 | 12／12 | — |
| S1 CUDA Graph PV | 140／140 | 0 | 12／12 | — |
| S2 solved-node PV | 140／140 | 46 | 12／12 | 0 |
| S3 solved-node + root VCF | 140／140 | 46 | 12／12 | 0 |

兩種預算合計，S2 與 S3 各產生 92 張勝利根證書。S2 另核對 72,608 張內部證書，S3 核對 72,643 張，逐筆通過完整棋規的獨立檢驗。三個深層見證棋面在 3 秒內都由 S2 和 S3 得到勝證。S3 在這批棋面沒有增加根證明覆蓋，S2 已能證出 11 plies 的例子。這批證書不涵蓋其他可能的強制勝局。[固定棋例](results/tactical_cases.json) · [逐次消融](results/tactical_runs.csv) · [獨立驗證的證書壓縮檔](results/proof_certificates.json.gz)

在 3 秒的 46 次有勝利根證書決策中，S2 的中位數為 1.87 ms、1 次 simulation，S3 為 0.69 ms、0 次 simulations。S3 有 44 次由 root VCF 直接返回，深度 11 的兩次決策則回到 solved-node 搜尋。142 次 VCF 呼叫中的最長一次為 1.63 ms。這個省時只適用於該批可快速證明的局面。

開發消融比較三個新配置與各自同權重的 S0，合計 12 局。S2 對 t31701 S0 取得 1 勝 1 敗，對 latest S0 取得 2 勝 0 敗。兩個 checkpoint 都保留固定戰術題命中率，S2 有額外證明，安靜局面的延遲差落在 25 ms 門檻內。依預定規則由 latest S2 進入主比較，另以 t31701 S2 作跨 checkpoint 對照。S3 保留為可重跑的消融配置。開發得分只用於選擇，正式得分以新的 seeds 確認。

## 正式勝負與工作配置

正式棋力證據和工作配置由凍結賽程與獨立重播資料產生，含 Native、Stochastic 與單邊探索的 External 各自的直接 W／D／L、分色、Relative Elo、區間、有效樣本與固定邊敏感度。採用門檻預先以主配置對同權重原版的 Stochastic 配對區間判斷。[正式棋力與最終配置](results/final_strength.md) · [凍結賽程、設定與模型 SHA](results/formal_config.json)

正式賽程在首局前凍結，共 160 局（Native 24、Stochastic 112、External 24），保守估計 4 小時 40 分。Stochastic 的同權重及跨 checkpoint 主配對各 20 個 seed blocks，共各 40 局。對原始 t31701 P0 與 External 對 Rapfi 各 10 個 blocks，共各 20 局。Native 的原生重複檢查與次要基準配對各自記錄。排程一律成對交換先後手，全部從空盤開始，每手 3 秒，batch 1。

**最終工作配置為 latest DDQN + S2 solved-node + CUDA Graph。** 3 秒 Stochastic 對同權重原版 PV 為 36 勝 4 敗，配對得分 90%，條件 95% 區間 80.0%–97.5%。Native 同一配對為 4 勝 0 敗，只有兩個 seed blocks。對原始 t31701 P0 為 19 勝 1 敗（85%–100%）。這些結果支持整體配置在等時間下改善，正式賽程沒有單獨估計 CUDA Graph 與 solved-node 的棋力貢獻。

兩個 S2 checkpoints 的直接配對為 latest **22 勝 18 敗**，區間 50.0%–62.5%。latest 執黑 20 勝、執白 2 勝。20 個 blocks 只有 13 份 D4 去重棋譜。所有 cohort 的 Elo 皆出現 separation，Stochastic 的定錨還依賴固定邊。據此把 latest 選作工作配置，保留 t31701 的競爭力未定。

官方 250615 Rapfi 採 BEGIN／TURN 時，latest S2 在 Native 為 0 勝 4 敗，在 External 為 1 勝 19 敗（5%，條件 95% 區間 0%–15%）。External 有 17 份不同棋譜，latest S2 執白 10 局全敗。兩個條件均支持 Rapfi 在本輪條件下明顯領先。增量 Alpha-Beta、Neural AB-P 等次要對手的直接樣本很少，維持 Unresolved。

正式對局累計 3 小時 29 分 41 秒，開發對局累計 52 分 53 秒。正式 160 局和開發 32 局全部獨立重播，正式棋譜共 5,737 手，307 張對局證書全部通過獨立檢查，無 fallback。四個權重檔通過 SHA-256。開發階段中斷後保留已完成棋譜，從未完成局恢復。最終輸出修正了 bootstrap 回傳布林值的 JSON 序列化，重新匯出同一批對局。[驗證清單](results/verification.json) · [正式棋譜](results/formal/games.csv) · [逐手決策](results/formal/decisions.csv)

補上序列化回歸案例後，既有研究回歸與 Phase 7D 專項測試共 **284 項通過**。[回歸紀錄](results/regression.txt) · [執行階段時間戳](results/stage_times.json)
