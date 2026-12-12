# Phase 4 Pilot

[固定局面結果](pilot.csv) 含 64、256、1,024 次 UCT simulations，各預算皆完成。1,024 次在三個棋例耗約 2.01–2.74 秒。每次以完整合法動作作 uniform random rollout，早期局面 rollout 較長。這裡驗證合法性、預算及可重跑性，選到的落子會隨預算與隨機 rollout 變化。

測試以可精確判定的立即勝利子局面核對 terminal backup，也用固定 neural value 驗證逐手負號，另查 visit count、取消及快照隔離。設定見 [config.json](config.json)。
