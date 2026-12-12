# 4,000 局續訓驗證

## 來源與 checkpoint

- 續訓自原 1,000 局 `latest.resume.pt` 啟動，實體檔重新計算的 SHA-256 為 `89edc85a04948400b6b99d577b78637bb1bec0e7455dee16babd9798e5d86680`。Trainer 從複本恢復 33,190 個 positions、973 次更新及完整訓練狀態。複核原 1,000 局的 50 輪訓練紀錄與 1,000 份棋譜，均與續訓輸出的前綴一致。
- 驗證第 1,020–4,000 局每 20 局的 150 組新 milestones，另核對 final latest 和 A/B 兩槽。逐組重算 weights 和 full-resume SHA-256，檢查所有 checkpoint 的訓練設定與 1,000 局來源相同。原 51 組 milestone manifests 整合供追溯。完成時的獨立複本續訓探針於 14.39 秒退出，新增 0 局。[完整 manifest](checkpoint_manifest.json) · [啟動、退出與恢復計時](training_config.json)

## 訓練與評估

- 在 `jason-research` 使用 `python -m pytest -q --import-mode=importlib experiments --ignore=experiments/exp_004_gomoku/runs --ignore=experiments/exp_004_gomoku/demo/web`。最終回歸結果為 230 passed，耗時 74.70 秒。
- 獨立五格視窗重播全部 4,000 局，核對棋規、終局、起始狀態、每手 128 次模擬及 300／600 局處的 curriculum 邊界。追加 3,000 局全部從空盤開始。以棋譜重建每輪樣本計數、FIFO 組成、淘汰量、累積 gradient updates 及 update credit，與 200 輪正式記錄完全一致。
- 從四個新增 frozen checkpoint 的 full-resume 逐筆檢查共 40,000 筆保留的 replay samples。棋盤視角、合法點上的 128-visit fractions、歸一化、signed terminal targets、版本與 FIFO 次序均與重播一致。
- 823 筆固定搜尋、531 筆 Value 預測、20 局 frozen holdout 與 294 局配對均已核對。新增評估包含 368 筆固定搜尋、236 筆 Value 預測與 138 局對戰。歷史固定棋例、Value、逐局棋譜和逐手資料均與正式 1,000 局結果逐列一致。以同一獨立棋盤還原勝防標籤、合法落子、終局及 WDL，並核對預算、seed 和交換先後手。
- 首次評估啟動在選取指定 checkpoint 時遇到 `KeyError: 0`，未啟動搜尋。修正迴圈使用指定 milestone 清單後，完整評估一次通過。 [評估進度](evaluation_log.txt) · [首次評估錯誤紀錄](evaluation_first_attempt.txt)

## Notebook 與 Demo

- [Formal 4000 Notebook](../../formal_4000.ipynb) 在 `Python (Jason Research)` kernel 以 `nbconvert --execute` 完整執行，讀取訓練、固定評估、顏色分層和對戰結果。
- Desktop Tk Demo 在 CUDA 載入 4,000 局 weights-only checkpoint。Neural Policy 與 AlphaZero-style 的實際落子和合法機率與 core policy adapter 一致。AlphaZero-style 的 8 次 smoke-test simulations 和 root visits 一致。
- Web Portal 尚未同步 4,000 局模型。正式續訓與評估在獨立 CLI 程序完成。
