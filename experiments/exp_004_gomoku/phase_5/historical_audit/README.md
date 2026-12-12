# Phase 5 Final · Historical Policy and Value Target Audit

以 Enhanced AlphaZero 正式 Self-Play 的凍結模型、原始 Replay 標籤和歷史 seeds，檢查搜尋預算是否提供可驗證的學習方向。第 300／700／1,100、1,380／1,780／2,200、2,600／3,260／3,860 局後的模型各生成一輪候選資料。以 seed 620500 在預選輪次交錯抽樣，每局至多一題並排除 D4 等價位置。優先選可證明的 +1／−1，並保留一般未知局面。

- **Archive Policy** 取自當輪結束的 full-resume Replay。以 position sequence 查找後核對棋盤、版本、stage、family、policy mask、value source、實際終局回報及 manifest。
- **Raw** 為相應模型在完整合法集合上的 Neural Prior 與 Neural Value。另保存 Radius 2 重新正規化後的未導引 Prior 指標。
- **Reconstructed** 使用歷史 β、Dirichlet α=0.03、權重 0.25 及前 20 手溫度規則。以歷史候選和 Replay 向量推進 RNG，核對抽樣前綴的實際落子。128／512／1,024／2,048 共用同樹快照。歷史 Replay 未保存 mean root Q，128 的 Root Search Value 為重建。GPU 排程造成的 Policy 差異用 128 的 total variation 核對。
- **Ground Truth** 用全部合法動作和兩套證明程序。+1 表示當前方可在三手內強制勝利。−1 表示所有合法落子都會讓對方接續三手內強制勝利。Unknown 局面只比較 distributions、rank 和 entropy。
- **Continuation** 取每階段 game index 最小的兩個已證明 +1 樣本。128 和 2,048 各自從同歷史棋面、模型、參數和 RNG 續演至合法終局。

## 重跑

```powershell
$W = 'tmp/exp004_final/audit'
$M = 'experiments.exp_004_gomoku.phase_5.historical_audit'
conda run --no-capture-output -n jason-research python -m "$M.audit" --output $W
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
conda run -n jason-research python -m "$M.report" --work $W --output experiments/exp_004_gomoku/phase_5/results/historical_audit
```

[歷史稽核與 Phase 5 結案](../results/historical_audit/report.md)
