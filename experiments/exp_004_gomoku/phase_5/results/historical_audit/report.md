# EXP-004 Phase 5 Final · 歷史 Policy 與 Value Target 稽核

原始 128-simulation Policy Target 已在這批歷史棋面提供可核對的戰術改進。1,024 次是值得驗證的高預算候選。2,048 次再修正一個 1,024 次未解的樣本，但同一批反事實續演已在 128 次全部兌現必勝。Phase 5 研究結案，5B.3 高預算控制訓練標記為 **Deferred**。

## 歷史資料與重建

三個 Curriculum stages 各 20 個一般搜尋棋面，共 60 個 D4 去重棋面及九個原始 frozen versions。兩套 full-legal 戰術證明得到 36 個強制勝、3 個強制敗及 21 個 Unknown。A／B／C 的 +1／−1／Unknown 分別為 10／3／7、13／0／7、13／0／7。Ground Truth 在 +1 題檢查對手全部合法回應，−1 題檢查當前方全部合法落子。抽樣偏向短期戰術機會。所有 −1 只出現在 A，不能用本樣本識別不同 stage 的敗局 Value 差異。[方法與重跑](../../historical_audit/README.md) · [版本、SHA-256 與設定](config.json)

歷史 Policy 向量由該輪 full-resume Replay 取回，模型版本與棋盤逐題核對。依已保存的搜索與落子 seeds、歷史 β、實際候選數及原 Policy 向量推進 RNG。128 重建與 60 個歷史 Policy 向量的 total variation 均為 0。原始訓練檔只保存實際 Value Training Target，未保存 mean Root Search Value。下表 128 的 Root Value 來自同設定重新搜尋。Policy 一致性已驗證，原歷史 Q 無可用數值進行對照。[逐棋面證據](fixed.csv)

| 評估來源 | 已知必勝 Top-1 | 正解機率質量均值 | 對 ±1 的 Value MSE | 搜尋耗時中位數 | Neural evaluations 中位數 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural Prior／Value | 29／36 | 66.83% | 0.503062 | — | — |
| 歷史 128 target | 34／36 | 92.40% | — | — | — |
| 重建 128 | 34／36 | 92.40% | 0.019322 | 1.30 s | 10 |
| 512 | 33／36 | 91.69% | 0.001741 | 3.67 s | 40 |
| 1,024 | 35／36 | 92.23% | 0.000601 | 4.67 s | 73 |
| 2,048 | 36／36 | 93.09% | 0.000258 | 5.67 s | 103.5 |

相對於 Raw，128／512／1,024／2,048 的 correction 分別為 5／4／6／7 題，regression 皆為零。以歷史 Policy 為比較基準，512 有一題從對變錯，1,024 修正一題，2,048 修正兩題。後期樣本 3866／28 的唯一正解是 action 141。其質量由 128 的 18.8% 上升到 1,024 的 27.5%，到 2,048 才以 44.0% 成為 Top-1。Top-1 按分布最大值取最小索引，與原對局的抽樣落子分欄保存。對 21 個 Unknown，2,048 相對原始 Policy 的平均 TV 為 0.495，只表示分布改變。整體 entropy 自歷史 128 的 1.509 降至 2,048 的 1.118 nats。[各階段統計](summary.csv) · [預算曲線](audit.png)

## Value Target 和完整續演

39 個已證明的搜尋棋面全部採實際 Terminal Outcome Target，與獨立證明沒有衝突。兩個錯誤的歷史 Policy Top-1 仍搭配正確的 Terminal Outcome Target。另核對六個直接戰術局面，使用 Exact Value Target，六個歷史終局也都一致。這是兩種 label source 在指定樣本下的觀察結果。

Raw Neural Value 在 +1 棋面平均低估 0.519，在三個 −1 棋面平均高估 1.151。重建 Root Value 在 128 時的對應偏差為 −0.017 和 +0.490，2,048 為 −0.009 和 +0.045。MSE 降幅主要來自三個 A 區必敗局面的高估修正。搜尋可讀取局部 exact leaves，因此此結果不能證明 neural Value 已校準或歷史 training target 造成後續 Value 變化。

六個初始可證明 +1 的棋面，共 12 局完整配對續演。128 和 2,048 都是 6 勝 0 負，Terminal Outcome 與 exact value 一致率均為 100%。兩組每局只有第一手需要搜尋，之後由直接勝防決策結束。本組顯示在短期必勝樣本上的天花板。稽核未確認長程局面的高預算 Value Target 品質。[直接戰術對照](exact_controls.csv) · [反事實完整棋譜](continuations.csv)

啟動到完成約 **1 分 02 秒**。棋面和原始標籤準備 5.3 秒，固定診斷 44.3 秒，續演 0.8 秒。表中逐棋面耗時包含同一凍結模型的跨樹 GPU 排程等待，不等於單手延遲或訓練成本。

## 訓練預算判斷

若 Phase 7 規格之後要做長時間訓練，先把 **128 作控制組、1,024 作高預算候選**。1,024 在本題集取得 35／36，接近 2,048 的 36／36，neural evaluations 中位數少約 29%。512 已大幅修正 Root Value 誤差，但 Policy Top-1 低於原始 128。正式選擇前需要在同一起始 checkpoint、同 GPU 時間及與戰術富集題分離的固定評估集比較。這輪沒有執行該訓練。
