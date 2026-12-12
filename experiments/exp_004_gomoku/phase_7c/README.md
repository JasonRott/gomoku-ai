# EXP-004 Phase 7C · Empty-board playing strength and search profiling

Study baseline `1aecac8f984d994d9034bb377fe1fe5ee6f8e56b`. The benchmark uses frozen checkpoints, the production policy adapters, their existing engines and the verified Rapfi Windows AVX2 release 250615. Phase 7C is a separate measurement cohort.

## 評估設計

- 正式對局由空盤開始，15×15 Freestyle，黑先，batch 1。搜尋每手 3 秒，沒有獨立 nodes／simulations 限制。Python 的迴圈以平台最大整數為形式上界。Classical Alpha-Beta 保留相當於棋盤容量的結構深度上界及原生 4,096-entry transposition table。Rapfi 保留官方配置深度 99。Raw、Random 與非搜尋 heuristic 量測原生延遲。
- Native 保留策略原生候選、抽樣及平手解法。以低至高的相鄰策略鏈連通 19 種專案配置，再增加核心配對及 Rapfi 連線。Rapfi 分別對 latest Raw + Tactical、兩個 P0、兩個 PV 與定錨 DDQN。核心和指定的 Rapfi 配對執行第二個獨立 seed 做重複性檢查。
- Stochastic 仍由空盤開始，每局前 6 plies 在既有搜尋的 root visits 或 DDQN 合法 Q 內取小範圍候選。Visits 必須至少達最高訪問數的一半並按相對 visits 抽樣。DDQN 的 Q 差上限 0.2，局部 softmax 溫度 0.1。Random 在探索階段只抽 Radius 2，空盤使用 H8，其餘時間保留原生 Random。對無個別分數的策略維持其原動作。若有精確戰術判定，維持該策略原選擇。Rapfi 的核准介面未提供可重現的 seed 與等質候選抽樣，故只列 Native。
- Pilot 對兩組核心配對從空盤開始，比較 top-1／2／3 結束的六手序列。若 top-3 相較 top-2 增加不同前綴且替換動作不超過 12 次，採 top-3。其他情況採 top-2。每局使用四條獨立 RNG 子流，分別為黑白原生搜尋與黑白探索。相同 seed 交換座位，以配對為抽樣單位。
- 計算成本 pilot 與正式統計隔離。根據成本 pilot 的核心局中位耗時，以約 9,000 秒的核心 Stochastic 目標反推五組配對的相同 seed 數，上限 10 組、下限 4 組，對應 40 到 100 局。確定後不因中途勝負而改動。初篩與核心配對分開存檔。

## 不確定性

每個 cohort 獨立以 Bradley–Terry 擬合。使用 `logit(p_black) = r_black − r_white + b_black`，和棋的 fractional outcome 為 0.5。Enhanced DDQN 1M 定錨 1,000，報告 ridge λ=1/16 與 λ/4、4λ 的敏感度。線性規劃另查分離。點估計利用連通比較網路，排序不確定時保留名次範圍。

Stochastic 同一配對 seed 的交換座位局整組重抽。不同獨立 seed 偶然走出同一棋譜時保留。Native 主估計將雙方都無原生隨機決策時，相同座位與完整棋譜的重跑折疊。PUCT、神經策略或其他含 seeded 平手與 rollout 的配置保留獨立 seeds。反映實務重複性的保守敏感度另折疊未使用隨機 rollout 時觀察到的相同棋譜。表列全 seed 與此保守估計。Bootstrap 固定比較網路，在各配對層重抽有重複的 seed，單一 block 的初篩邊維持固定。只靠單次座位對的策略不報 sampling interval。區間以這批測試配對與空盤賽制為條件。

## 重跑與恢復

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OMP_NUM_THREADS = '1'
$m = 'experiments.exp_004_gomoku.phase_7c'
$w = 'tmp/exp004_phase7c'
conda run --no-capture-output -n jason-research python -m "$m.benchmark" --output $w --stage all
conda run --no-capture-output -n jason-research python -m "$m.profiling" --work $w
conda run --no-capture-output -n jason-research python -m "$m.reporting" --work $w --output experiments/exp_004_gomoku/phase_7c/results
```

Benchmark 以專用檔案鎖和 SQLite 在每局保存後記錄。中斷後用同一指令與輸出目錄重新開始，已完成棋譜逐筆重用。失敗局從空盤重新執行。正式對局結束後才執行 profiler，避免診斷改變決策時間。

[研究報告](Report.md) · [Native Elo](results/elo_native.csv) · [Stochastic Elo](results/elo_stochastic.csv) · [完整棋譜](results/games.csv) · [逐手決策](results/decisions.csv) · [Profiling 明細](results/profiling_functions.csv)
