# Phase 5 正式驗證

## 正式研究

- **Regression**：`python -m pytest -q --import-mode=importlib experiments --ignore=experiments/exp_004_gomoku/runs --ignore=experiments/exp_004_gomoku/demo/web`，在 `jason-research` 通過 230 個測試，耗時 76.06 秒。包含原 DDQN、UCT、PUCT、Phase 4A–4C、AlphaZero 搜尋、training、batch inference、D4、legal mask、value perspective 與 checkpoint 的測試。
- **完整訓練重播**：以獨立五格視窗實作重播 1,000 局，核對回合次序、合法性、終局、Stage A／B／C 的 300／300／400 局、棋譜與初始 prefix、33,190 個樣本與每手 128 次搜尋。獨立重建每輪 FIFO、Stage／family／version 組成、淘汰量、暖機與 update credit，核對 973 次 gradient updates。非空 curriculum prefixes 與評估棋面在 D4 canonical key 下無交集。空盤是預先指定的開局及成本參考。
- **Replay targets**：從 100／300／600／1,000 局的 full-resume 檔讀取尚留在 FIFO 的全部 3,686／9,583／10,000／10,000 筆樣本，逐筆核對 current-player 棋盤、合法點的 128-visit fractions、完整分布總和、真實終局 signed reward、sequence、Stage、family 與 version。
- **Checkpoint 完整性**：驗證 0 局及每 20 局的 51 組 checkpoint，以及 latest 與 A/B 兩槽，每組均含 weights-only 和 full-resume。重讀 SHA-256 耗時約 1.90 秒。[完整 manifest](checkpoint_manifest.json)
- **正式評估**：獨立核對 29 個戰術棋面的可行勝防點，驗證 455 筆搜尋的合法落子、root visits 與預算，重播 20 局 Value holdout 和 156 局配對對戰。核對 295 筆 Value 預測的 target、player perspective 與平方誤差，並核對配對中的開局、seed、顏色、逐手預算與 WDL。[評估設定](evaluation_config.json) · [評估進度記錄](evaluation_log.txt)

## Launcher 與恢復

首次 launcher 因 PowerShell 的日誌寫入呼叫失敗退出，當時尚未啟動 trainer。修正後獨立初始化。該程序在第 17 輪中斷，原程序未留下 exit code，最後一筆進度為 15／20 局及 948 個未提交 moves。續跑時重新驗證第 320 局 checkpoint 的 SHA-256，約 18 秒後恢復至 10,373 個已提交 positions 和 260 次更新，再重跑整輪。最終棋譜與訓練稽核確認沒有重複計數。完成後以複製的 checkpoint 跑正式 `--resume` 入口，14.42 秒退出，保留 1,000 局並新增 0 局。[Launcher 摘要](launcher.txt) · [訓練 stdout](training_stdout.txt) · [訓練 stderr](training_stderr.txt) · [計時與程序退出](training_config.json)

## Notebook 與 Demo

- **Notebook**：使用 `Python (Jason Research)` kernel 以 `nbconvert --execute` 完整執行 [Formal 1000 Notebook](../../formal_1000.ipynb)，成功讀取訓練、戰術、Value 與 WDL 成果。
- **Desktop**：Tk Demo 在 CUDA 載入 1,000 局正式 weights-only checkpoint。Neural Policy 和 AlphaZero-style 都執行了一次實際 Demo 落子，與共用 policy adapter 的落子和概率一致。AlphaZero-style 也核對 8 次 smoke-test simulations 與 visits。
- **Web**：正式 checkpoint 尚未同步至共用 Portal，本次正式模型的載入與落子 smoke test 在 Desktop 完成。
