# EXP-004 Phase 5 · Formal AlphaZero 1,000

基準為 `372c557b9be5a012781dde5a85e17c513c22df2f`。正式 run 使用獨立本機輸出 `tmp/exp004_phase5/formal_1000`，以既有 seeds 從零初始化。架構、超參數、PUCT、更新及對局規則沿用 [Phase 5 Pilot](README.md)。

## 執行與恢復

```powershell
.\experiments\exp_004_gomoku\phase_5\run_formal.ps1
.\experiments\exp_004_gomoku\phase_5\run_formal.ps1 -Resume
```

正式累積預算為 1,000 局。Stage A 是 1–300、Stage B 是 301–600、Stage C 是 601–1,000。若日後核准延續，resume 必須保留 `--formal-budget 1000`；只調高 `--games`，超出 1,000 的部分仍為 Stage C。此流程包含每 20 局的 milestone、輪替 A/B、SHA-256、同目錄檔案鎖與完整 stdout／stderr。Launcher 的 `attempts/*-launcher/` 另有 UTC offset、耗時、合併 log 和程序退出紀錄。

Ctrl+C 沿用 round 交易規則。正在 self-play 的輪次會被捨棄，還原 RNG 後由已提交 checkpoint 重跑。若正在更新，完成該輪才保存。可另用 run 目錄內的 `STOP` 檔發出合作式停止，確認程序已退出後移走該檔再 resume。未經核准的交易與模型輸出維持原位。

## 預先固定的評估設計

- **固定棋例**含 Phase 4C 與 Pilot 的 17 個既有案例，以及 12 個預先生成的新棋例，共 29 個。新增棋例具 26／27 手合法棋譜，超出 curriculum prefix 長度上限。開始評估前，另用所有正式初始局面的 D4 canonical key 逐一交叉檢查。空盤保留作成本與安靜盤參考。
- **預算**為 0／100／300／600／1,000 局 checkpoint 各 64／128／256。1,000 局另單獨逐盤計時六個 Pilot 代表局面，並在兩個 Pilot 防守棋例檢查 1,024。批次中的 decision latency 含等待其他盤推論或落子。單局 latency 單獨報告。CSV 同時提供依 Visits 的 `visit_rank` 與沿用 Pilot、依 Visits 再依 Q 排序的 `search_rank`。實際落子依然以 Max Visits 選擇，平手用 seeded uniform。
- **Value** 分為 exact tactical 和 frozen policy outcome。後者由 Random／Tactical 與 Pattern Heuristic 在五個開局交換顏色，共 20 局。每局從初始手數起每五手及終局前一手取樣。同一批棋面對五個 checkpoint 評估，保留己方視角的 −1／0／+1。校準以各分箱的平均 value 對平均 signed outcome，和棋為 0。Value 不是單一二元勝率。
- **棋力**主要比較五個 checkpoint 的 128-simulation PUCT 對四個固定基準，每個配對 3 個開局及 seed × 2 種顏色，共 120 局。1,000 局對 0／100／300／600 的直接配對再加 24 局；1,000 局 Raw Policy 對 Random／Pattern Heuristic 另 12 局。相同開局與 seat/ply RNG key 用於各 checkpoint。所有評估關閉 noise 與 temperature。固定外部基準沿用各自預算，C2 有 128 simulations 上限並保留其已驗證的早停。

## 產出

```powershell
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_5.formal_eval --run tmp/exp004_phase5/formal_1000 --output tmp/exp004_phase5/formal_1000_eval
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_5.formal_report --run tmp/exp004_phase5/formal_1000 --evaluation tmp/exp004_phase5/formal_1000_eval --output experiments/exp_004_gomoku/phase_5/results/formal_1000
```

固定棋例與 Value 評估按單元保存。對戰每局完成且獨立核對終局後即寫入本機 SQLite，重跑只處理未完成的棋局。若重跑時同組待評估局數改變，GPU batch shape 可能不同，逐局棋譜可能受浮點誤差影響。正式 self-play 另用獨立五視窗 replay 重新分類立即勝、唯一防守與多威脅，按 checkpoint 區間、stage、model version 輸出。完整 weights、optimizer、replay 和 SQLite 留在本機。 [正式報告](results/formal_1000/summary.md) · [Notebook](formal_1000.ipynb)
