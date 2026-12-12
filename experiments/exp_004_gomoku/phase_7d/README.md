# EXP-004 Phase 7D · Final search optimization and strength confirmation

基準為 `d230fd3cef17b51f4090bd28bb130e87efeda018`。本資料夾使用 Phase 7 已凍結的 DDQN，分析 batch 1 推論加速、可驗證戰術證明及等時間直接配對。現有策略介面仍預設使用原先的搜尋規格。

## 重跑

從 repository root 執行，使用既有 `jason-research` Conda 環境。Rapfi 250615 路徑預設沿用 Final Integration 已驗證的官方 Windows AVX2 檔案。

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$env:OMP_NUM_THREADS = '1'
$m = 'experiments.exp_004_gomoku.phase_7d'
$work = 'tmp/exp004_phase7d'
$out = 'experiments/exp_004_gomoku/phase_7d/results'
conda run --no-capture-output -n jason-research python -m "$m.rapfi_audit" --output "$work/rapfi.json"
conda run --no-capture-output -n jason-research python -m "$m.validation" --output $work --stage backend
conda run --no-capture-output -n jason-research python -m "$m.validation" --output $work --stage micro
conda run --no-capture-output -n jason-research python -m "$m.validation" --output $work --stage classical
conda run --no-capture-output -n jason-research python -m "$m.opening_audit" --output $work
conda run --no-capture-output -n jason-research python -m "$m.validation" --output $work --stage tactics
conda run --no-capture-output -n jason-research python -m "$m.tournament" --output $work --stage all
conda run --no-capture-output -n jason-research python -m "$m.reporting" --work $work --output $out
```

Backend、classical 與歷史 opening audit 可各自保存。Tactical matrix 逐棋例原子寫入 `tactics_cache`，使用同一 backend 與輸出路徑可恢復。對戰以專用 lock 與 SQLite 在每局合法重播、核對證明後保存。使用相同指令與目錄可重啟未完成棋局。既有賽程、設定與已保存棋譜會核對後繼續使用。更改權重、策略設定或方案時使用新目錄。

對戰期間可用 `Get-Content "$work/tournament_progress.log" -Wait -Tail 10` 查看逐局進度。若程序中斷，先重跑上述 `tournament` 指令。報表產生器在正式棋譜數與凍結賽程一致後才輸出排名、工作配置，以及完整獨立檢驗證書的 gzip 封存。

## 結果口徑

S0 是原始 PV，S1 使用經驗證的加速 backend，S2 加入獨立 solved-node 狀態，S3 再加入 root VCF。雜湊、每次驗證、法定色序、樣本數與停止條件收錄於 [Final Phase 7 Report](Report.md)。
