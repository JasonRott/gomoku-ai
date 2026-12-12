# EXP-004 Phase 7 · 正式訓練結果

Search-enhanced DDQN 於 2026-12-11 05:32:08（台北時間）正常結束，launcher 和 Conda 退出碼均為 0。累積有效時間 **8 小時 1 分 16.5 秒**，包含最後一輪與 checkpoint 寫入驗證。正式執行的程式版本為 `fd109f5a045ad99ef42f3553272c72d9ea52cecd`。[完成狀態與稽核計數](summary.json) · [正式設定](config.json)

| 階段 | 輪次 | 對局 | Transitions | Gradient updates | Policy Evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 170 | 3,400 | 60,605 | 13,901 | 47.62% |
| B | 151 | 3,020 | 60,219 | 15,055 | 42.51% |
| 合計 | 321 | 6,420 | 120,824 | 28,956 | 45.08% |

總計完成 37,181,312 次 simulations。包含存檔在內，平均每小時生成約 800 局與 15,063 筆 transitions，執行約 3,610 次更新。整體有 54,462 筆有效 Policy 標籤，其中 37,377 筆來自有證據的搜尋、10,665 筆唯一必要防守、6,420 筆立即勝。所有完整棋譜皆不同，D4 canonical state 比例為 86.82%。訓練中黑勝 3,796 局、白勝 2,624 局。對手採混合抽樣且模型持續更新，這些勝負用於描述訓練資料分布，棋力比較留待固定模型的配對評估。[逐輪 loss、資料分布及運算紀錄](training.jsonl)

以獨立五格棋規逐局重播 6,420 局，核對 120,824 手的合法性、局終結果、直接戰術、搜尋預算、Policy Evidence 和更新計數。重新計算並驗證 18 份 checkpoint manifests 的 weights-only 與 full-resume SHA-256，含 15 份里程碑、兩份 Recovery 和最終模型。[Checkpoint manifests](checkpoint_manifest.json) · [稽核程式](../../audit_run.py)

最終模型及完整恢復檔位於本機 `tmp/exp004_phase7/formal`，同目錄保留原始逐局資料。

| 本機檔案 | SHA-256 |
| --- | --- |
| `latest.model.pt` | `8e06518cc52d74393927cef6224ea177e64bdb2acd481e003be621b4d0ba8655` |
| `latest.resume.pt` | `1d6cb51e09bad9b2a8ca06083777946f73beb04d682d2c65aa2b5a5705c45638` |

重跑稽核可從 repo root 執行下列命令。

```powershell
conda run -n jason-research python -m experiments.exp_004_gomoku.phase_7.audit_run --run tmp/exp004_phase7/formal --output tmp/exp004_phase7/audit_recheck
```
