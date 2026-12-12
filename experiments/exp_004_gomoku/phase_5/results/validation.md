# Phase 5 Pilot

沿用 Phase 4 PUCT 介面。以獨立初始化的 64-channel/4-block 網路在 CUDA 跑兩輪，各 1 局、4 simulations/手、4 updates、batch 16。第二輪從完整 checkpoint 續訓。合計 200 手、8 次更新、2.11 秒、約 94.9 transitions/s，GPU peak allocation 約 32.3 MiB。Phase 6 以該 weights-only 模型完成 frozen 評估。縮小預算以單獨驗證生成、更新與評估流程，正式訓練仍採每手 64 simulations 與每輪 20 局。

測試涵蓋合法 priors、visits、勝負標籤、masked CE 梯度、D4 policy target、weights-only 與完整保存。PUCT 單葉次序推論，實際效能主要受逐葉 CUDA dispatch、資料搬移與 rollout 前後的 CPU tree bookkeeping 影響。本次未以 profiler 分解比例。[訓練記錄](pilot.jsonl) · [checkpoint manifest](pilot_manifest.json)
