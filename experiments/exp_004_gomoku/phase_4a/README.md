# EXP-004 Phase 4A · MCTS Candidate Reduction & Action Selection

**正式研究**　七個固定局面、三個 simulation budgets、三個 seeds，另有六局配對對戰。[研究摘要](results/summary.md) · [驗證紀錄](results/validation.md)

**Interactive Demo**　Desktop 可用相同核心執行 A、C，已驗證從選取策略、Step、顯示診斷至 Pause 的流程。[Desktop Demo Guide](../demo/Demo_Guide.md#desktop-demo)

## 模型與設定

| 版本 | Tree 與 Rollout 的候選集合 | 根節點最後選擇 |
| --- | --- | --- |
| A | Full Legal | Max Visits |
| B | Radius 2 | Max Visits |
| C | Radius 2 | Visits then Q |

Radius 2 取 $A(s)\cap\bigcup_{p\in O(s)}\{a:\lVert a-p\rVert_\infty\le2\}$，其中 $A(s)$ 是完整合法集合，$O(s)$ 是所有已落子格。15×15 空盤只取 H8。可逆棋盤每次擴展按當前棋面重建候選集合。Rollout 逐手將新棋子的鄰域併入並排除所有占用格，與每步從棋面重新計算等價。基於連通棋盤，非空的非終局必有鄰近空格。棋規的完整合法集合維持原定義。

三組的 Tree Selection 使用 $Q(s,a)+\sqrt{2}\sqrt{\log N(s)/N(s,a)}$，未造訪的 edge 優先，平手用傳入的 RNG。每手使用新 Tree，Uniform Random Rollout 執行至終局。終局回報取進入節點後輪到的玩家視角，backup 每經過一手乘以 $-1$，故 edge 的 $Q=W/N$ 為其父節點玩家視角。和棋為 0，γ=1。搜尋使用棋規本身判定終局，可以遇到立即勝負。三組皆採幾何或完整候選與 uniform rollout，沒有 tactical filtering、pattern ranking、神經先驗、terminal-aware solver 或 progressive widening。

C 最後按 $(N,Q)$ 字典序排序，在達到該排序最大值的動作中等機率抽樣。根節點建立後，若中斷時完成數為零，從當前根候選等機率抽樣，並回傳 `fallback=True`。搜尋進入時若取消已生效，或期限已耗盡，沿用 `Cancelled`。桌面 Pause 會丟棄未提交的動作。

## 重跑方式

在 Repository 根目錄執行：

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_4a.pilot
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_4a.report
```

[設定](results/config.json)保存棋譜、seeds、版本與預算。[固定局面 CSV](results/pilot.csv) 含兩個 root dict、深度與 rollout 長度分布。[對戰 CSV](results/games.csv) 保存每局完整 trajectory。另可用 [Notebook](phase_4a.ipynb) 重跑一次並讀取存檔。

CLI 會即時顯示完成決策、局數與每八手的對戰進度，並將 traceback 寫入 `tmp/exp004_phase4a/pilot.log`。每個決策與每局完成後用 SQLite 交易保存。在同一工作目錄重跑同一條命令會跳過已完成的項目，執行到一半的局會由初始開局重算。若要多開或比較另一版程式，請指定獨立的 `--work` 與 `--output`。

Root coverage 為已訪根動作除以候選數。Revisited simulations 定義為根動作先前已被訪問的完成 simulations，因此等於完成數減已訪根動作數。Tree depth 計已走過的 tree edges，Rollout length 計 leaf 之後的落子數，tree 內直接終局時長度為零。戰術標籤由獨立評估程式從完整合法空格檢查。必要防守樣本要求當前玩家沒有立即勝點、對手只有一個立即勝點。標籤無法被搜尋讀取。

策略適用於 15×15 Freestyle Gomoku 的合法非終局快照。搜尋按需建立 Tree，沒有訓練覆蓋表。原 UCT、PUCT 與 Phase 6 比較名單沿用各自入口。未來可用 `search(..., rollout_policy=...)` 提供另一個 rollout policy，其回傳起始玩家回報及 rollout 長度，並在取消時還原棋盤。獨立 Terminal-aware Search 可透過相同 `Snapshot`、RNG、預算與 `Decision` 邊界接入 Policy Adapter。
