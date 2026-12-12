# EXP-004 Final Integration

此目錄提供 Frozen Strategy Registry、Tournament、Bradley–Terry 報告及研究總結。Portal 的 Gomoku 對局與研究頁重用同一 Registry，既有 Desktop 入口保持相容。

最終補充對戰使用固定 latest 權重，在獨立 [Closure 賽程與驗證](closure/README.md) 比較 S2／S3。下方 Fast、Standard、Strong、Extended 是較早的 Tournament cohort。Portal 的新 Standard 快捷配置使用 3 秒及補充驗證的 Demo 選擇。

## 執行與恢復

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OMP_NUM_THREADS = '1'
$module = 'experiments.exp_004_gomoku.final_integration'
$run = 'tmp/exp004_integration_final'
conda run --no-capture-output -n jason-research python -m "$module.tournament" --output $run --stage pilot
conda run --no-capture-output -n jason-research python -m "$module.tournament" --output $run --stage all
conda run --no-capture-output -n jason-research python -m "$module.reporting" --work $run --output 'experiments/exp_004_gomoku/final_integration/results'
```

`--stage screen` 只跑 Fast／Standard／Strong 初篩，對應排行榜明確標記 `--provisional`。`--stage main` 完成主榜與 Fixed512，`--stage all` 接續 Extended。執行中可查看 `$run/tournament.log`，每局完成後逐筆寫入 SQLite。按 Ctrl+C 後可用同一指令恢復，未完成棋局重新跑，已保存的棋譜不重算。不同裝置或 checkpoint 版本使用新輸出目錄。預設運算窗口 3 小時，`--wall-hours` 可縮短窗口，把資源留給 Rapfi 或 Extended。達窗口上限時保留已完成棋局。若已單獨完成成本量測，可用 `--skip-pilot` 啟動主賽。

## 賽制與上限

- Fast 0.1 秒、Standard 1 秒、Strong 5 秒、Extended 30 秒。全採獨立單局 batch 1。Enhanced DDQN 1M 在每個 cohort 單獨定錨 1,000。Fixed512 單獨輸出棋力比較。所有賽程都保存完整座位與 seed。舊評估資料只用來設計候選與開局隔離。
- 15 種代表策略在 Fast／Standard／Strong 對 Enhanced DDQN 1M 各用 2 個共同開局。輪轉排程涵蓋空盤、集中、分散、中局四類。從 Strong 初篩選前四個候選。初篩平手時依 Phase 6／7B 已記錄的候選優先順序決定。前四個互打並交換先後手，首兩名之間用 20 個不同開局確認。Extended 選合併 Strong 結果的前兩名，與同一 anchor 在一個新開局交換座位。這是 3 小時窗口下的補充對照。
- Alpha-Beta 無 node cap，預設 depth 上限是整個棋盤容量 225。每個 MCTS 時間條件有 1,000,000 次模擬的技術 guard。實際停止原因、耗時、超額、推論呼叫及模擬數逐手記錄。Raw 和 Heuristic 採原生決策，全部訓練探索關閉。
- 對相同策略座位與棋譜去重後，使用 logistic fractional outcome 擬合 `logit(p_black) = r_black - r_white + black_effect`。勝／和／敗依序用 1／0.5／0。L2 ridge λ=1/16 防止 separation 發散，另外計算 λ/4 與 4λ 的敏感度。Elo 尺度為 `1000 + 400 r / log(10)`，anchor 的 `r=0`。重抽完整開局叢集，保留交換座位資料，並將跨開局的重複棋譜連結。圖不連通或節點缺失的 resample 被拒絕，其數量及不確定性均逐 cohort 附上。提名同一數據帶來選模偏差，區間以已確定賽程為條件。

[最終研究報告](Final_Report.md) · [整合 Notebook](Final_Integration.ipynb) · [Standalone demo](../../../README.md#quick-start)
