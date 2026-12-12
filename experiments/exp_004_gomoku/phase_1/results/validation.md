# Phase 1 驗證

棋盤進行逐手 make/unmake，終局回報依玩家視角為勝 +1、和 0、負 −1。使用合法軌跡檢查四方向、長連、棋盤邊界、和棋及非法落子。獨立 `full_scan` 掃描長度 5 的視窗，與 incremental 判定核對。兩種尺寸各 8 局，trajectory seed 為 404，Zobrist seed 為 4042026。另核對 undo 後的快照、歷史與重算 hash，以及 D4 映射下的合法格與 mask。不可變快照的 NumPy 編碼每次另建陣列。
