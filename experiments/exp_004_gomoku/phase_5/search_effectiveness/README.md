# EXP-004 Phase 5B · Search Effectiveness & Budget Scaling

基線 commit 為 `86cdbd1300f173dbd6f18faf2da41fbb7df4fb4a`。本實驗使用 Pretrained、2,400 和 4,000 局的 frozen Enhanced AlphaZero。權重與 architecture metadata 逐組核對正式 SHA-256 manifest。既有 Original、Enhanced、DDQN 成果可直接回查。[Enhanced AlphaZero 正式報告](../results/enhanced/summary.md)

## 搜尋與證明

Raw 使用完整合法動作的神經 prior。Pure PUCT 使用相同合法集合，Enhanced PUCT 先用完整勝防判定，再在一般節點使用 Radius 2。兩種 PUCT 皆使用 `c=1.5`、每層反號的 Negamax mean return、Max Visits、seeded tie-breaking。所有評估的 noise、temperature 與 guided prior 關閉。消融只換成候選內 Uniform Prior 或把未知非終局 leaf value 設為 0。兩項皆關閉時跳過神經推論。C2 仍使用自己的 UCT 與 Tactical Rollout，因此是外部基準。

新增棋例共 40 個。Ply 指從待決棋面開始的一次單方落子。3／5-ply Forced Win 須在指定 horizon 內，對每個合法防守反應皆能證明攻方勝。唯一必要防守指根節點只有一手能拒絕對方接著 3-ply 的 forced win，合計 4-ply horizon。

證明從全盤合法集合開始。防守方有立即勝可終止該攻方證明。如果攻方有兩個不同立即勝點，一手無法同時封鎖。攻方只有一個立即勝點時，忽略所有不佔該格的防守，因為下一手已證明即勝。3-ply 證明中，非終局的第一步須建立兩個勝點。在 5-ply 的首步沒有上述精確限制時完整展開。證明器使用獨立 bit windows，另一套座標視窗程式交叉查核全套正解。所有格的證明與候選半徑無關。棋型 metadata 將 double-three、four-three 與複合威脅和證明結果分開。Unknown 代表指定界限內沒有建立本題所需的證明。

新棋例對 Enhanced 正式／Pilot、原正式／Pilot 起始局面，Expert、原固定及 Value holdout 做 D4 排除。正解只進入離線診斷；搜尋不接收標籤。

## 預算與對戰設計

固定搜尋為 64／128／256／512／1,024／2,048／4,096。每棵樹累積節點與備份，在劃定預算複製選擇用 RNG 讀取快照。相同 evaluator、seed、候選集合、相同數值運算路徑下，快照與獨立搜尋逐項一致。固定結果的 latency 涵蓋跨局推論等待，Raw 推論時間按同批棋面攤提。First correct visit 代表第一次訪問任一已知正解，和最終落子是不同量。PV 由選定根動作沿現有最大 visits 後繼讀取，僅供分析。Q 和 root mean value 為搜尋估值。

對戰先依新棋例 512／2,048／4,096 的合計命中選主 checkpoint，平手以最新為先。消融代表在新棋例 512／2,048 依命中選取。模擬數篩選均以兩個共同開局且交換顏色，Alpha-Beta 使用獨立 256／512／1,024／2,048 node ceilings。根據 Raw、DDQN、Alpha-Beta 的篩選表現，從 512 與 2,048 挑一個與 128 做額外配對，覆蓋另一個歷史開局及四個新的合法安靜開局。4,096 保留在篩選，並另有少量 Pure PUCT 和消融。等時間實驗每局獨立推論，單一共用開局掃描 0.1／0.5／1／2／5 秒，再針對 1 秒的主要對手做額外配對。原生 Raw、Pattern、DDQN 直接決策。超額按全策略呼叫耗時計，單次節點操作或推論無法被硬中斷。

WDL 逐開局、顏色與篩選／擴增分層。同一開局和 seed 的交換先後手是一個 cluster。百分位 bootstrap 只重抽 clusters，少量 clusters 的區間僅作描述。報告保留相同完整棋譜的計數，跨不同 budget 的重複也可回查。

## 重跑

```powershell
$W = 'tmp/exp004_phase5/search_effectiveness'
$M = 'experiments.exp_004_gomoku.phase_5.search_effectiveness'
conda run --no-capture-output -n jason-research python -m "$M.cases" --root tmp/exp004_phase5 --output "$W/cases.json"
conda run --no-capture-output -n jason-research python -m "$M.verify_cases" --cases "$W/cases.json" --output "$W/proof_audit.json"
conda run --no-capture-output -n jason-research python -m "$M.fixed" --root tmp/exp004_phase5 --output $W --cases "$W/cases.json"
conda run --no-capture-output -n jason-research python -m "$M.matches" --root tmp/exp004_phase5 --output $W --cases "$W/cases.json"
conda run --no-capture-output -n jason-research python -m "$M.fixed" --root tmp/exp004_phase5 --output $W --cases "$W/cases.json" --serial-probe
conda run -n jason-research python -m "$M.report" --work $W --output experiments/exp_004_gomoku/phase_5/results/search_effectiveness
conda run -n jason-research python -m pytest --import-mode=importlib experiments/exp_004_gomoku/phase_5/search_effectiveness/checks.py
```

固定局面以批次、對局以完整一局保存至本機 SQLite。輸入一致時，重跑會接續。對戰如果中斷，fixed simulation lane 可能因 GPU batch shape 改變而產生微小數值差異；等時間 lane 本來就受實際硬體負載影響。報告保留時間超額與 fallback。

[研究報告](../results/search_effectiveness/summary.md) · [驗證](../results/search_effectiveness/validation.md) · [Notebook](search_effectiveness.ipynb)
