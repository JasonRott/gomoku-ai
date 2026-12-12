# EXP-004 · Final Strategy Selection

基準版本為 `473c75bc85d5815e23e28eb917cf19666d87549a`。Phase 7D 的工作配置為 **latest DDQN S2／CUDA Graph**。權重 SHA-256 為 `8e06518cc52d74393927cef6224ea177e64bdb2acd481e003be621b4d0ba8655`。

44 局補充對戰、獨立重播與唯讀快照已完成。Demo Standard 採 **latest S3／CUDA Graph／3 秒**。這是達到預先指定條件的工程選擇。[完整結果](Results.md)

補充驗證使用同一權重及 backend，兩方均從空盤開始，每手共用 3 秒，batch 1。S3 先執行 Root VCF（至多 0.3 秒、800 次候選、9 plies）。若沒有證明，將耗時從 S2 的搜尋時間扣除。已證勝負與 MCTS mean Q 分開儲存。和或敗的完整分支證明要求合法動作完全覆蓋，局部唯一防守則須驗證所有其他動作皆可被一步擊敗。

| Cohort | Paired seed blocks | 局數 | 開局 |
| --- | --- | --- | --- |
| Native | 804120–804121 | 4 | 雙方原生 |
| Stochastic | 804160–804179 | 40 | 雙方沿用 Phase 7D 前六手 Top-2 及戰術保護 |

每 block 交換先後手。按 block 重抽 95% 區間。Native 樣本主要用於確認色序與不同棋譜。另從實際對局選取最多 18 個 D4 去重的唯讀快照，分別跑固定 512 次與 3 秒，不回寫正式棋局。

採用 S3 的競技門檻為 Stochastic 得分區間下限高於 50%，且證書全部通過驗證、無 fallback、單手最大超額至多 150 ms、Unknown VCF p95 至多 30 ms。工程採用另要求得分區間下限至少 40%、快照至少新增一個證明且無流失，兩者皆無證明的 3 秒 Neural Evaluations 中位比率至少 0.9。其餘情況維持 S2。工程門檻不能用於證明等價或 Non-inferiority。

## 執行及保存

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OMP_NUM_THREADS = '1'
$closure = 'experiments.exp_004_gomoku.final_integration.closure'
$results = 'experiments/exp_004_gomoku/final_integration/closure/results'
conda run --no-capture-output -n jason-research python -m "$closure.selection" --output tmp/exp004_closure --publish $results
```

以同一指令恢復。SQLite 逐局寫入，進度與錯誤可查 `tmp/exp004_closure/progress.log`。未提交的棋局從頭重跑。出口包含凍結賽程、逐手資料、證書、配對結果、VCF 成本及 Demo 選擇。Dashboard 以最後發布的 `selection.json` 識別補充結果。原 Phase 7D 結果繼續由 [正式報告](../../phase_7d/Report.md) 提供。

See the standalone repository's [validation guide](../../../../docs/VALIDATION.md) for the release checks.
