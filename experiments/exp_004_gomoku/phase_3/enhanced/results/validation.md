# Enhanced DDQN 試跑與驗證

## 試跑設定與結果

以 seed 404、正式網路及更新參數，由隨機權重開始，指定 10,000 transitions 並完成最後一局。Windows、PyTorch 2.13.0+cu130、RTX 4070 SUPER。所有增強功能啟用，試跑只涵蓋 Stage A。

| Games | Transitions | Updates | Mean Huber loss | 最後一局 mean loss | 訓練秒數 | Transitions/s | GPU peak allocation |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 573 | 10,004 | 1,252 | 0.012642 | 0.022658 | 79.74 | 125.46 | 242.3 MiB |

Current DDQN 共決策 5,300 次，其中 Greedy 45 次（0.85%）、Guided 3,897 次（73.53%）、Random 1,358 次（25.62%）。在 573 局中，對手為 Random 67、Tactical 157、Pattern 273、Alpha-Beta 44、Current 32。對應的整局雙方 transitions 分別為 1,436、3,089、4,327、499、653。Historical 在此階段尚未加入。下次決策 ε=0.9810，ρ=0.7375。

[試跑曲線資料](pilot_curve.csv)與[設定、計數、SHA-256](pilot_summary.json)可獨立回查。[策略呼叫次數、平均耗時與時間占比](pilot_policy_cost.csv)以 55.51 秒策略呼叫時間為分母，另列占 79.74 秒訓練時間的比例。Guided 與 Pattern 對手合計約 47.87 秒，占訓練時間 60.0%。Alpha-Beta 每次平均 26.47 ms。

## 代表性策略成本與時間推估

[策略耗時表](policy_profile.csv)使用五個固定局面，每個策略各五次，含空盤、散佈開局、兩個中盤及直接成五。一般局面，固定 200/500 node Alpha-Beta 約 27–31/71–74 ms，Pattern 約 5–12 ms，凍結 Historical 約 0.8–1.0 ms。Alpha-Beta 的 profile 固定走搜尋分支以量測兩個 node budgets，pilot logger 另記錄實際 90/10 混合呼叫成本。

[分階段時間表](time_projection.csv)估計 Enhanced 從零到 1M 約 2.8 小時。假設此硬體上的 Stage A 費用可外推到 B/C，雙方各約半數手，同一 Stage 各對手平均局長近似。以分段 ε/ρ 及對手機率加權，Historical 採獨立 profile 的單手成本，gradient update 頻率採每四手。用 warm-up 前的非策略成本估固定開銷，再用整段 pilot 剩餘時間估每次梯度更新約 18.2 ms。這是單次硬體量測的推估，未納入完整 checkpoint I/O、正式評估、Historical 模型載入及對局分布改變。Loss 與吞吐量可驗證訓練管線，棋力與長期穩定性須由正式 frozen matches 與戰術評估確認。

## 測試紀錄

- 全專案 126 項 pytest 測試通過。神經網路 subprocess 同時涵蓋既有 DDQN、AlphaZero 與 Enhanced 檢查。
- 驗證 Global Context 的遠端棋格梯度與非線性 head、Negamax 符號、terminal target、合法 mask、clipping、softmax 抽樣、強制戰術、Stage 邊界與歷史池 FIFO。
- 小型 CPU 測試比較完整執行與 checkpoint 分段執行。計數、Replay、RNG、Online/Target tensors 完全相同。Demo adapter 與 frozen evaluator 使用相同權重及 seed 時，動作與合法 Q-values 相同。
- 評估 smoke test 在固定、近終局的合法棋盤跑完 60 局並輸出 CSV、Elo、完整棋譜與 PNG。八個戰術局面另以獨立五格窗口驗證。PowerShell 正式腳本通過語法解析。
- 以實際 Original 完整 checkpoint 在獨立目錄匯出 333,652 初始里程碑，確認仍為 10,000 局、82,164 次更新。來源 weights-only 與 full resume 的 SHA-256 和原 manifest 相符。

兩條 1M 訓練、正式比較與消融均待執行。模型、Replay Buffer 與完整 training.jsonl 存於 Git 忽略的 `runs/enhanced_pilot/`。
