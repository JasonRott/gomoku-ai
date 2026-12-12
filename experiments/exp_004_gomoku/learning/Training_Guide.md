# EXP-004 訓練與評估

驗證環境為 Windows、Python 3.12.16、PyTorch 2.13.0+cu130、CUDA runtime 13.0、NVIDIA Driver 610.88、RTX 4070 SUPER 12 GB。從 repo root 安裝已驗證的附加依賴。CPU 可用相同 wheel 並指定 `--device cpu`。[官方 wheel 說明](https://pytorch.org/get-started/previous-versions/)

```powershell
conda run -n jason-research python -m pip install -r experiments/exp_004_gomoku/learning/requirements-cu130.txt
```

## 經典訓練入口

以下為原 DDQN 的正式預算與既有評估入口。DDQN Pilot 使用 `--pilot` 並輸出至 `runs/pilot/`。正式訓練從零初始化，預設輸出至 `runs/formal/`。可用 `--output` 為各 replication 指定不同資料夾。 `--help` 顯示模型大小、replay 容量、batch、探索與搜尋選項。

```powershell
$exp = 'experiments/exp_004_gomoku'
$train = 'experiments.exp_004_gomoku.learning.train'
conda run --no-capture-output -n jason-research python -m $train ddqn --device cuda --games 10000

conda run --no-capture-output -n jason-research python -m $train ddqn --device cuda --games 10000 --resume "$exp/runs/formal/ddqn/latest.resume.pt"

conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.phase_6.evaluate --device cuda --seconds 0.05 --openings 2 --replications 1 --ddqn "$exp/runs/formal/ddqn/latest.model.pt" --az "$exp/runs/formal/az/latest.model.pt" --output "$exp/runs/evaluation/representative"
conda run --no-capture-output -n jason-research python -m experiments.exp_004_gomoku.demo
```

按 Ctrl+C 會在當局／當輪更新結束後儲存。Games、transitions、gradient steps 為累計預算。Transition 上限在完整局之間檢查，可能多出一局內的手數。完整 resume 含 optimizer、replay、RNG、計數與 AZ 未完成的更新，僅載入自己信任的 resume 檔。Weights-only 模型可用於 `--warm-start`、評估與 Demo。各 checkpoint 的 JSON manifest 另存設定與 SHA-256，模型及 replay 二進位檔留在 Git 排除的 `runs/`。CUDA 在不同驅動、裝置或算子下有數值差異。

評估預設對指定模型進行先後手配對 round robin；逐 checkpoint 評估可用 `--focus DDQN` 或 `--focus AlphaZero-style` 與對應模型路徑。Decision time 包含策略的全部呼叫時間。Search time cap 在節點／模擬間檢查，單次推論可能超出時間。Search nodes 與 simulations 是不同成本單位。Elo 以全體平均 1000 居中，採同一 L2 懲罰與對手池。它是相對擬合，受池內策略與開局影響。

正式 DDQN 原入口保留。AlphaZero 新版設定、Pilot 與預算從下方的 Phase 5 入口開始。原 AZ checkpoint 仍可依舊架構讀取。

## Phase 3 Extension

在 repo root 重跑 Enhanced 10k-transitions pilot 時指定新的目錄。

```powershell
$module = 'experiments.exp_004_gomoku.phase_3.enhanced.train'
$run = 'experiments/exp_004_gomoku/runs/enhanced_pilot_repeat'
conda run --no-capture-output -n jason-research python -m $module enhanced --device cuda --transitions 10000 --output $run
```

`--help` 列出獨立開關及 `--temperature`。例如 `--no-guidance` 將原本 Guided 的機率分給 Random，`--no-curriculum` 固定 Stage A，`--no-opponents` 將對手固定為 Current。續訓還原原始開關、RNG、optimizer、target、replay、對手計數及 Historical Pool。選用同一 run 的 `--resume <目錄>/latest.resume.pt` 及原 `--output`，累積預算用 `--transitions` 指定。

核准正式預算後，從 repo root 執行以下指令。

```powershell
.\experiments\exp_004_gomoku\phase_3\enhanced\run_formal.ps1
```

腳本依序顯示 **Original Training → Enhanced Training → Evaluation**。訓練約每 5 秒顯示累積 transitions、已完成對局、gradient updates、上一局的 mean loss、ε、ρ、curriculum stage、本次執行的吞吐與時間估計、GPU peak allocation。評估顯示已完成和預定的對局數、開局族群及黑白策略。初始化、SHA-256 核對、checkpoint 保存、恢復、curriculum 變更與階段結束會另外顯示。

腳本預設以 `runs/formal/ddqn/latest.resume.pt` 的 Original 333,652-transitions checkpoint 為來源。可用 `-Baseline` 指向有配套 JSON manifest 與 model 的備份。Original 在 `runs/phase3_extension/original/` 續訓，Enhanced 在 `runs/phase3_extension/enhanced/` 初始化及續訓。使用 `-Output` 可指定另一個本機輸出目錄。作業系統檔案鎖會拒絕另一個正式腳本，同一訓練輸出目錄也有獨立檔案鎖。鎖在程序退出時釋放。

每約 5 分鐘在一局結束後交替保存 `recovery_0`、`recovery_1`。每槽包含 model、full resume 和 SHA-256 manifest。正式里程碑照原計畫保存；結束或 Ctrl+C 則在完整對局後保存 `latest`。請等待畫面顯示保存完成。中斷後重跑同一條 PowerShell 指令，訓練階段會從 `latest`、兩個 recovery 槽和里程碑中選擇 transition 計數最高、SHA-256 驗證通過的一份。已達預算的階段會跳過訓練。超出恢復點的 `training.jsonl` 尾段會保留在 `interrupted_*.jsonl`，以免再次累計。Original 續訓前的歷史里程碑不補建。請預留數 GB 本機空間。

每次啟動在 `runs/phase3_extension/attempts/<時間與識別碼>/` 保留 `stdout.log`、`stderr.log`、`events.jsonl`、`launcher.log` 及 launcher 退出紀錄。Python traceback 存在 `stderr.log`，原生 worker 退出碼在 `events.jsonl`。PowerShell 按 Ctrl+C 可能先停止顯示，請在 `stdout.log` 確認 checkpoint 已保存，並以 `events.jsonl` 的 worker 和 runner 退出紀錄為準。若整個程序樹遭強制終止，可能只有啟動事件；下次啟動會提示找不到上一輪的退出紀錄。各階段的逐局指標依舊保存於各自的 `training.jsonl`。

`runs/phase3_extension/evaluation/` 保存 `games.csv`、`wdl.csv`、`head_to_head.csv`、`elo.csv`、戰術表、`checkpoint_efficiency.csv`、`learning_curves.png`、`summary.md` 及完成時的 `complete.json`。預設 seed 406，空盤一組，中央 5×5 與全盤各三組六手合法開局，各自交換先後手。Elo 各開局族群分別估計、全池平均 1000。重複棋譜保留並標記，同一開局族群與同一先後手配對的重複項不計入摘要。少量開局屬初步效果量量測。

Demo 選用 DDQN 策略後，為各座位選擇 Original 或 Enhanced 對應的 weights-only `.model.pt`。兩種架構都由共同 loader 依 checkpoint metadata 建立；早期 checkpoint 無架構欄位時採用 Original head。

## Phase 5 Global-context AlphaZero

新版採 `az_global_context_v1`，正式入口是 `experiments.exp_004_gomoku.phase_5.training`。已完成的 100 局 Pilot、Profiling、評估與重跑指令見 [Phase 5](../phase_5/README.md)。正式訓練需另指定新的本機輸出路徑，並以 `--formal --formal-budget N --games N` 明確選擇累積 game budget。到中途里程碑可將 `--games` 設為較小且為 20 的倍數，保留原 `--formal-budget`。續訓加 `--resume`，維持相同模型、推論和 curriculum 設定。

每 20 局完成 gradient updates 後，先保存輪替 A/B recovery，再保存 milestone。Ctrl+C 停在已提交輪次，恢復時重做尚未完成的 self-play 輪次。權重、optimizer、FIFO Replay、各 RNG stream、curriculum、update credit 和累積計數皆在 SHA-256 驗證的 resume 內。每次執行的完整 Python stdout／stderr 放在 `attempts/`。Desktop 的 **Neural Policy**、**AlphaZero-style** 選用新版的 weights-only `.model.pt`。

1,000 局正式設定的 Windows launcher 位於 `experiments/exp_004_gomoku/phase_5/run_formal.ps1`。可傳入 `-Output <local-directory>` 指定另一個正式 run 路徑。續跑同一條軌跡時使用相同路徑並加上 `-Resume`。當 checkpoint 已達 1,000 局，resume 驗證與載入後即退出。固定的 curriculum 邊界是第 300 與 600 局。完整命令、評估與檔案格式見 [正式訓練指南](../phase_5/Formal_1000.md)。

4,000 局續訓使用獨立輸出目錄。複製已驗證的 1,000 局 checkpoint 三件組與已提交日誌後，以 launcher 的 `-Games 4000 -Resume` 接續。這個參數只調整停止上限。內部 `--formal-budget 1000` 及原 curriculum 邊界照舊，第 1,001 局起繼續以空棋盤進行 Stage C。來源 SHA-256、複製流程及沿用歷史評估的命令見 [4,000 局續訓指南](../phase_5/Formal_4000.md)。

Enhanced AlphaZero 使用獨立的 Expert Pretrained 模型與輸出目錄。Launcher 的 `-EnhancedPretrained` 會驗證 500-update expert checkpoint，啟用 Enhanced 搜尋及 4,000 局 curriculum。加入 `-Pilot` 可使用獨立 Stage A seed，正式訓練執行 `-Games 4000`。同一輸出目錄的恢復使用 `-Resume`。完整流程、合法動作與 targets 以及三種推論模式的評估命令見 [Enhanced AlphaZero](../phase_5/enhanced/README.md)。
