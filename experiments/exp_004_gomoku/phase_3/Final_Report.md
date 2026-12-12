# EXP-004 Phase 3 最終報告

兩組 DDQN 各完成 1M transitions。正式比較保留兩組完整 checkpoint 曲線；補充評估選用七個 checkpoint，加入三種固定 node budget 的 Alpha-Beta。模型在評估時凍結，採 greedy legal action 與隨機等值選擇。

## 訓練設計與成本

共同設定為 current-player 雙平面、64 channels、4 residual blocks、Negamax Double DQN、γ=1、Adam 1e−4、batch 256、uniform replay 200k、warm-up 5k、每 4 手更新、每 1k updates 同步 target，以 D4 增強及 Huber loss。Original 用純 self-play 與完整合法動作的 ε-greedy。Enhanced 另加入 global average/max context、非終局 target clipping、三階段 opponent pool、歷史模型與 guided exploration。Enhanced 獨立初始化。

| Checkpoint | Transitions | 對局 | Updates | 累積訓練秒數 |
| --- | ---: | ---: | ---: | ---: |
| enhanced_333652 | 333,652 | 19,460 | 82,164 | 2,908 |
| enhanced_500000 | 500,025 | 28,021 | 123,757 | 3,967 |
| enhanced_750000 | 750,018 | 39,372 | 186,255 | 5,462 |
| enhanced_1000000 | 1,000,004 | 49,747 | 248,752 | 6,956 |
| original_333652 | 333,652 | 10,000 | 82,164 | 1,670 |
| original_750000 | 750,012 | 33,348 | 186,254 | 3,675 |
| original_1000000 | 1,000,008 | 44,272 | 248,753 | 4,870 |

## Sample Efficiency 與 Computational Efficiency

下表以原正式評估的相同三個 Classical Baselines、相同開局，在相近 transition 里程碑比較平均對局得分。此處以每局等權，故六手開局共占 12/14；括號列累積訓練分鐘。完整 learning curves 另提供依 transitions 與訓練時數的比較。

| Transition milestone | Original 得分（分鐘） | Enhanced 得分（分鐘） |
| ---: | ---: | ---: |
| 333,652 | 61.9% (27.8) | 92.9% (48.5) |
| 500,000 | 52.4% (41.0) | 95.2% (66.1) |
| 750,000 | 81.0% (61.2) | 85.7% (91.0) |
| 1,000,000 | 95.2% (81.2) | 95.2% (115.9) |

[原評估學習曲線](enhanced/results/formal_evaluation/learning_curves.png) · [原評估成本](enhanced/results/formal_evaluation/checkpoint_efficiency.csv)

## 補充棋力評估

13 個策略以七個固定開局交換兩個座位，合計 1,092 局。其中 378 局依開局、seed 和模型雜湊重用，714 局為補跑。1,092 局為同開局族群、黑白配對與完整棋譜下的不重複對局。Alpha-Beta 採 depth 4、radius 2、200／1,000／10,000 nodes，無 wall-clock cutoff。

### 對基準策略的得分

每個格子彙整該對手的 14 局。和局計 0.5。各開局族群與角色的 W/D/L、平均局長及決策時間見明細。

| DDQN | Random | Tactical | Pattern | AB200 | AB1000 | AB10000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original_1000000 | 100% | 100% | 86% | 86% | 64% | 50% |
| original_333652 | 100% | 86% | 0% | 0% | 0% | 7% |
| original_750000 | 100% | 100% | 43% | 50% | 43% | 29% |
| enhanced_1000000 | 100% | 100% | 86% | 93% | 86% | 86% |
| enhanced_333652 | 100% | 100% | 79% | 86% | 71% | 57% |
| enhanced_500000 | 100% | 100% | 86% | 86% | 86% | 57% |
| enhanced_750000 | 100% | 100% | 57% | 64% | 71% | 71% |

### 分開局族群的 Elo 與固定棋例

三個 Elo 分別由同一個 13 策略池的各族群對局重新擬合，平均 1000，logistic ridge 0.001。戰術表重用原正式評估中各四個獨立的立即成五、唯一必要防守棋例。

| 策略 | 空盤 Elo | 集中開局 Elo | 均勻開局 Elo | 立即成五 | 唯一防守 |
| --- | ---: | ---: | ---: | ---: | ---: |
| original_1000000 | 1197 | 1257 | 1123 | 3/4 | 3/4 |
| original_333652 | 633 | 669 | 635 | 4/4 | 0/4 |
| original_750000 | 958 | 1089 | 982 | 4/4 | 2/4 |
| enhanced_1000000 | 1417 | 1422 | 1364 | 4/4 | 4/4 |
| enhanced_333652 | 1081 | 1172 | 1250 | 4/4 | 4/4 |
| enhanced_500000 | 1320 | 1220 | 1364 | 4/4 | 4/4 |
| enhanced_750000 | 1277 | 1160 | 1290 | 4/4 | 3/4 |
| AB200 | 866 | 1040 | 1061 | — | — |
| AB1000 | 1081 | 1124 | 1048 | — | — |
| AB10000 | 1236 | 1101 | 1086 | — | — |
| Random | 256 | 237 | 239 | — | — |
| Tactical | 560 | 468 | 496 | — | — |
| Pattern Heuristic | 1119 | 1040 | 1061 | — | — |

兩個 1M checkpoint 直接對戰，Enhanced 的勝／和／負為 **11/0/3**。以三個 Alpha-Beta 預算及三個開局族群等權彙整，七個候選中得分最高的是 **enhanced_1000000**（87.0%）。
相同 1M transitions 預算下，Enhanced 的紀錄訓練時間是 Original 的 1.43 倍。等樣本與等時間比較可由上表及原學習曲線讀取；checkpoint 間的得分變化未必單調。

[逐局棋譜](enhanced/results/supplementary_evaluation/games.csv) · [W/D/L、耗時與搜尋深度](enhanced/results/supplementary_evaluation/wdl.csv) · [直接對戰矩陣](enhanced/results/supplementary_evaluation/matrix.csv) · [矩陣圖](enhanced/results/supplementary_evaluation/matrix.png) · [Elo](enhanced/results/supplementary_evaluation/elo.csv)

## Phase 6 候選與限制

- 建議以 Original 1M 與 Enhanced 1M 作同訓練 transition 預算的代表，保留 Original 333,652 作初版診斷對照。
- 原版 333,652 在早期獨立診斷的唯一防守為 0/8，八題來自同一棋例的 D4 變換。正式評估另有四個獨立防守例，樣本仍小。參考[初版診斷](diagnostic_10000/summary.md)。
- 每種模型只有一個正式訓練 seed，空盤只有一組先後手；Elo 為相對擬合，對開局、策略池與非傳遞性敏感。固定的七個開局可能低估其他局面的弱點。
- 新對局由多程序共享 GPU 與 CPU，保留的舊對局沿用原量測。決策時間反映各次執行條件。訓練秒數包含各自訓練的計時段，完整端到端耗時另受中斷與 I/O 影響。
- 多項 Enhanced 設計同時改變，單次比較不能辨認各組件的因果貢獻，也尚未驗證跨 seed 穩定性或對更深搜尋的泛化。

## 重跑

從 repo root 執行下列指令，使用已驗證的本機 weights-only checkpoint。保留完整逐局紀錄與 console log。使用相同參數重跑中斷的執行可接續已保存對局。正式對局不重跑，核對來源 SHA-256 後直接重用。

```powershell
$root = 'experiments/exp_004_gomoku/runs/phase3_extension'
conda run --no-capture-output -n jason-research python -u -X faulthandler -m experiments.exp_004_gomoku.phase_3.enhanced.supplement --root $root --output "$root/supplement_reproduction" --workers 10 2>&1 | Tee-Object "$root/supplement_reproduction.log"
```
