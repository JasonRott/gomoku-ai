# Phase 7 Preflight

- **GPU 端到端。** 獨立 Smoke 使用 batch 20、8 次搜尋、warm-up 32、短 Target sync，保留實際探索、對手抽樣、D4、Adam 和實際更新。兩輪共 40 局、781 筆 transitions、187 次更新。第一輪 406 筆 transitions 完成 93 次更新。第一、二輪的 Policy Evidence 比例為 28.3% 和 23.5%。兩輪分次啟動約 52 秒，另跑一條不中斷對照。正式 run 使用完整規格和獨立目錄。
- **初始化與恢復。** 起始 Online／Target 與已核對的 Phase 3 權重逐 tensor 相同，Optimizer 和 Replay 為空。從首輪 checkpoint 恢復後，最終 Online、Target、Optimizer、Replay、CPU／CUDA 與所有 NumPy RNG、歷史池和棋譜均與不中斷對照完全一致。獨立座標規則逐局重播 40 局。歷史模型載入的 RNG 消耗已隔離。
- **數學與回歸。** 既有 256 項加七項專項測試，共 263 項通過。包含 TD 合法遮罩／Negamax／clip、唯一防守的非零梯度、Evidence Gate、外部資料來源限制、D4、Replay 淘汰／warm-up credit 與 Target 更新。PS launcher 通過語法檢查。[回歸紀錄](regression.log) · [獨立比對紀錄](preflight.log)

重現時，用 `phase_7.training --smoke --rounds 1 --hours 1` 在同一新 Smoke 目錄啟動兩次。另一新目錄單次使用 `--smoke --rounds 2 --hours 1`。再用 `phase_7.verify_preflight --resumed <split> --control <continuous>` 比對。驗證器只讀取 checkpoints 和逐局資料。
