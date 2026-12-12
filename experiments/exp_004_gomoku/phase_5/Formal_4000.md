# EXP-004 Phase 5 · AlphaZero 續訓至 4,000 局

此實驗從 `7a826b9370d63aaed41422e951287ff99ad2e2ff` 的 1,000 局正式 checkpoint 接續。研究假設為追加 3,000 局純 self-play 後，Policy 能逐步學會基本攻守，並與 Value 一同改善。訓練沿用原 [1,000 局規格](Formal_1000.md) 的 visit 分布目標、終局 signed value、Full Legal PUCT 128、inference batch 20、FIFO replay 上限 10,000、replay ratio 8 及每輪 20 局。

## 續訓與恢復

從 repository 根目錄執行。先確認 source checkpoint，再將完整 checkpoint 三件組和已提交的棋譜與訓練日誌從原本機目錄複製至新輸出目錄。保存 source manifest 供後續稽核。原有效的 curriculum 邊界為第 300、600 局，故第 1,001–4,000 局都是 Stage C 的空棋盤對局。

```powershell
$Source = 'tmp/exp004_phase5/formal_1000'
$Output = 'tmp/exp004_phase5/formal_4000'
$Sha = (Get-FileHash "$Source/latest.resume.pt" -Algorithm SHA256).Hash.ToLowerInvariant()
if ($Sha -ne '89edc85a04948400b6b99d577b78637bb1bec0e7455dee16babd9798e5d86680') { throw 'Unexpected source checkpoint' }
if (Test-Path -LiteralPath $Output) { throw 'Output already exists. Use the resume command below.' }
New-Item -ItemType Directory -Path $Output
foreach ($Name in 'latest.json', 'latest.model.pt', 'latest.resume.pt', 'training.jsonl', 'games.jsonl') {
    Copy-Item -LiteralPath "$Source/$Name" -Destination "$Output/$Name"
}
Copy-Item -LiteralPath "$Source/latest.json" -Destination "$Output/source_1000.json"
```

第一次啟動及後續中斷時皆使用同一條命令。Launcher 維持 `--formal-budget 1000`，只將累積停止上限 `--games` 設為 4,000。正式 trainer 驗證 weights 和 full-resume 的 SHA-256，再還原 model、optimizer、replay、Torch／CUDA RNG、獨立亂數流、update credit 和累積計數。每輪先保存 A/B、再保存 milestone。Ctrl+C 或 `STOP` 檔沿用完整輪次重跑規則。

```powershell
.\experiments\exp_004_gomoku\phase_5\run_formal.ps1 -Output tmp/exp004_phase5/formal_4000 -Games 4000 -Resume
```

## 評估與產出

沿用 29 個固定棋例、20 局 Value holdout、三種配對開局和 seeds。直接讀取已發佈的 0／100／300／600／1,000 局數據，對 1,500／2,000／3,000／4,000 追加各 64／128／256 的固定搜尋，並對 4,000 局保留六個逐盤計時案例與兩個 1,024-simulation 防守案例。每個新 checkpoint 對四個外部基準各 6 局。4,000 局對 0／300／1,000／2,000／3,000 局各 6 局，另以 Raw Policy 對 Random／Pattern Heuristic 各 6 局。配對交換先後手，維持同一開局及 seed 下的比較。新增對局在完成後逐局存入本機 SQLite。

```powershell
$History = 'experiments/exp_004_gomoku/phase_5/results/formal_1000'
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.formal_eval --run tmp/exp004_phase5/formal_4000 --output tmp/exp004_phase5/formal_4000_eval --history $History --base-run tmp/exp004_phase5/formal_1000
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_5.formal_report --run tmp/exp004_phase5/formal_4000 --evaluation tmp/exp004_phase5/formal_4000_eval --output experiments/exp_004_gomoku/phase_5/results/formal_4000 --history $History
```

報告以相同固定棋例對照九個 checkpoint。訓練中造訪的戰術局面則按區間與顏色分開統計。正式報告及 Notebook 共用已驗證的 CSV／JSONL。 [研究報告](results/formal_4000/summary.md) · [驗證紀錄](results/formal_4000/validation.md) · [Notebook](formal_4000.ipynb)
