# Phase 3 Pilot

RTX 4070 SUPER，PyTorch 2.13.0+cu130。seed 404，64 channels、4 blocks。Pilot 用 batch 16、warm-up 16、replay 2,048、target 每 4 updates，以短時間觀察 replay、gradient、target sync 和續訓。由第 1 局與第 2 局的完整 checkpoints 分次續至 100 局。終點為 10,579 transitions、2,641 updates、累計訓練 21.26 秒（約 498 transitions/s），GPU peak allocation 約 16.1 MiB。時間排除初始程序及最後 checkpoint 寫入，以 CUDA 呼叫與 CPU 遊戲迴圈的 wall time 計。

測試涵蓋合法 mask、Double DQN online 選擇／target 評值、符號與終局、D4、快照、梯度及 target sync。Formal 預設保留 batch 256 與原定 10,000 局，pilot 吞吐量只反映小 batch。[記錄](pilot.jsonl) · [checkpoint manifest](pilot_manifest.json)
