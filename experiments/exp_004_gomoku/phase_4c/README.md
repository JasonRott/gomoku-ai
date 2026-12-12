# EXP-004 Phase 4C · Tactical-filtered MCTS

**正式研究**　固定局面、估值誤差與三個開局的配對對戰。[研究摘要](results/summary.md) · [驗證紀錄](results/validation.md)

**Desktop Demo**　既有座位選單新增 **Tactical-filtered MCTS**，使用 C2。直接決策顯示立即勝、唯一防守或多重威脅下的 best-effort defense，並列出零 simulations。一般搜尋沿用預算、Step、Pause 和診斷。[操作指南](../demo/Demo_Guide.md#desktop-demo)

**Web Demo**　目前 Portal 基線仍在本機工作樹，尚待同步。Phase 4C 的新策略入口與 smoke test 由 Desktop 提供。

## 判定與搜尋

Phase 4B 基線為 `293a8c7ba8b195fe1dafabe98514698d6e9a32bc`。所有版本沿用 Radius 2、空棋盤 H8、UCT 的 $c=\sqrt{2}$、Visits then Q、每手一棵新 Tree、終局 Rollout 和 $\gamma=1$ 的 Negamax Mean Return Backup。

完整勝點集合以 Phase 4B 位元遮罩套用至棋盤上所有合法空格。對目前玩家 $p$，依序使用下列規則。

| 判定 | Root | In-tree |
| --- | --- | --- |
| 己方有立即勝點 | 在己方勝點中 seeded uniform 選擇，局部值 +1。 | 直接回傳目前玩家視角 +1。 |
| 對方只有一個勝點 | 執行唯一必要防守，局部值未定。 | 第一次走訪就執行此 singleton edge。 |
| 對方有至少兩個勝點 | 在對方勝點中 seeded uniform 做 best-effort defense，局部值 −1。 | 直接回傳目前玩家視角 −1。 |
| 雙方都沒有勝點 | 隨預算執行原 UCT。 | 保留所有 Radius 2 candidates。 |

Freestyle Gomoku 每手只在一格落子，且棋子不會被移除。一個立即勝點至多能被該格的落子封鎖。己方無立即勝點，且對方有兩個以上時，任何合法手都會保留至少一個對方的立即勝回應。立即勝點一定距至少一個同色棋子 Chebyshev distance 1，因此包含於 Radius 2。這是完整合法集合上的局部論證，與 Radius 2 的多層完備性無關。

樹邊保存所抵達棋面的判定，local exact leaf return 和真實 `Board.winner` 分開。每一次完成模擬仍沿邊回傳 $v\gets -v$ 並用 $Q=W/N$ 更新。防守只排除特定的立即敗因。已證明結果沒有沿樹做多層 propagation。直接決策不執行模擬，標記 `exact_tactical_decision`，`root_exact_value` 與取樣 Q 分開。根建立後若因時限或取消而完成零次模擬，沿用原本 fallback。Demo 的取消工作不提交落子。

## 版本與重跑

| 版本 | Rollout | Filtering |
| --- | --- | --- |
| C0、C1、C2 | Tactical | 無、Root-only、All-tree |
| R0、R1、R2 | Random | 無、Root-only、All-tree |
| P2 | Pattern | All-tree |

從 Repository 根目錄執行。

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_4c.pilot fixed
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_4c.pilot matches
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_4c.report
```

兩輪使用 `tmp/exp004_phase4c/checkpoint.sqlite3` 逐決策或逐局保存。CLI 顯示固定局面和每六手進度，例外包含完整 traceback 於 `pilot.log`。重跑同一命令跳過已完成項目，未完成的局由開局與 seed 重跑。變更設定時請使用獨立的 `--work` 與 `--output`。 [Notebook](phase_4c.ipynb)

- [固定局面設定](results/fixed_config.json) · [逐筆決策與根統計](results/fixed.csv) · [彙總](results/fixed_summary.csv) · [配對 Q 誤差](results/paired_loss.csv) · [時限探針](results/timeout_probes.csv)
- [對戰設定](results/matches_config.json) · [完整棋譜](results/games.csv) · [逐手決策](results/decisions.csv) · [WDL](results/wdl.csv) · [效率與實戰戰術](results/efficiency.csv)

固定局面用獨立 ray-counting 遍歷完整合法集合，另用五視窗全盤掃描驗證。若對手在根節點尚無勝點，己方落子不會新增對手勝點。兩個安靜根局面改以固定對手見證手證明特定錯著會讓對手建立雙重立即勝點，並查核己方沒有反勝點。只有已證明且雙版本都訪過的動作列入配對 Q 誤差，$Q-(-1)=Q+1$。安靜根局面的候選縮減以首次判定的所有樹節點為分母，deterministic leaf 的 outgoing edges 視為零。統計的 rollout 長度只計實際執行的 rollout。
