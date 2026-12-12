# EXP-004 Phase 4B · Rollout Policy Comparison

**正式研究**　固定局面、Profiling、等模擬數及等時間配對對戰。[研究摘要](results/summary.md) · [驗證紀錄](results/validation.md)

**Desktop Demo**　使用既有座位選單、Worker、預算與診斷。新增 Tactical MCTS、Pattern MCTS，原始 UCT 和 Phase 4A Random MCTS 沿用原選項。[操作](../demo/Demo_Guide.md#desktop-demo)

**Web Demo**　現有本機 Portal 仍提供自己已登錄的策略。Phase 4B 的策略選項尚待 Portal 基線同步至版本控制，驗收範圍是 Desktop。

## 共用搜尋

基線是 Phase 4A Version C commit `ccdb71ae74b8cf18ac5f71c66224eb59083e9478`。三組都用 Radius 2、空盤 H8、$c=\sqrt{2}$、Visits then Q、新 Tree、終局回報與 $\gamma=1$ 的 negamax mean return backup。Tree Candidate Generator 只看幾何鄰域。三組的差異從 rollout leaf 開始。

| Rollout | 當前狀態的取樣規則 |
| --- | --- |
| Random MCTS | 直接使用 Phase 4A incremental bit mask，在所有 Radius 2 候選中等機率取樣。 |
| Tactical MCTS | 己方立即勝點優先。否則從對方的立即勝點等機率取一格，包括同時有多個威脅的情況。兩者皆空時在 Radius 2 中等機率取樣。 |
| Pattern MCTS | 勝防規則與 Tactical 相同。其他狀態使用 Phase 3 分數 $S(a)$，按 $p(a)\propto\exp((S(a)-\max_b S(b))/50)$ 取樣。 |

每個五連視窗的四枚同色棋子至多留下唯一勝點。所有可落下的立即勝點至少鄰接一枚棋子，因此皆在 Radius 2 中。Tactical 使用有效起點 bit mask 檢查四個方向，可避免座標跨列。Pattern 保留既有棋型、權重、compound threat 規則及候選順序。單步假設落子只改變穿過該格的棋線，線內的可加分數以差值更新，跨線 compound threat 仍按原規則計算。兩種 rollout 共享 reversible board，正常完成、取消或超時皆在返回前 make/unmake 還原。

## 執行與解讀

從 Repository 根目錄執行。

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_4b.pilot profile
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_4b.pilot matches
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_4b.report
```

兩輪共用 `tmp/exp004_phase4b/checkpoint.sqlite3` 及 `pilot.log`。每筆固定局面與每局完整棋譜皆用 SQLite 交易保存。CLI 印出固定局面進度和每四手的對戰進度，錯誤保留完整 traceback。中斷後重跑原命令會跳過已完成項目，未完成棋局會從相同開局及 seed 重新開始。若修改實驗規格，使用新的 `--work` 與 `--output`。

- [固定局面設定](results/profile_config.json)、[逐筆結果](results/fixed.csv)、[統計](results/fixed_summary.csv)、[截時探針](results/timeout_probes.csv)、[cProfile top self time](results/profiling.csv)。既有七局加五個手工構造的戰術例，三個固定 seeds，64／256／1,024 simulations。
- [對局設定](results/matches_config.json)、[完整棋譜](results/games.csv)、[WDL](results/wdl.csv)、[逐手成本](results/decisions.csv)、[效率彙總](results/efficiency.csv)。
- [Notebook](phase_4b.ipynb) 使用 Python (Jason Research) kernel，可重跑一個固定局面並讀取兩輪存檔。

固定局面的立即勝或必要防守由獨立五窗掃描得到。唯一必要防守僅在當前方無立即勝點、且對方只有一個立即勝點時成立。Correct-action rank 依 Visit Count、Q 排序，同分取相同名次。無 rollout 的 tree terminal 記作長度零，另外彙總實際呼叫 rollout 的長度。中斷的 rollout 時間單列，Incomplete rollout 的樣本不參與 backup。Wall-clock 配對中，deadline stop 代表按預算停止，零完成才使用原本的根候選 fallback。
