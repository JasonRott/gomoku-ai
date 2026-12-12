# Gomoku AI

**A learning-and-planning research project for 15 × 15 Freestyle Gomoku.**

This project studies when a trained model benefits from search, whether a tactical proof is worth the time it costs, and how to compare playing strength at equal decision budgets. It includes a playable web demo, a Tkinter desktop demo, frozen models, evaluation data, and the original research implementations.

## Quick start

Use Python 3.12 or 3.13. A GPU and pretrained weights are optional.

~~~sh
python -m venv .venv
~~~

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. On Windows or Linux, the following installs a CPU-only PyTorch build before installing the demo. On macOS, install PyTorch using its [platform-specific instructions](https://pytorch.org/get-started/locally/).

~~~sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[web,test]"
python -m gomoku_ai
~~~

Open [the local demo](http://127.0.0.1:8080) and enter the temporary sign-in code shown in the terminal. Create a game, set Black and White independently, and press **Start**. The model-free setup defaults to Human versus Pattern Heuristic. Play a move, use **Step** or **Auto Play**, and use **Save** and **Replay** to inspect the game. The options for each seat are grouped in separate tabs. The research dashboard is available from the game page.

For neural play, download weights into `models/` following the [model card](models/README.md). Raw neural policies and compatible PUCT configurations run on CPU. Phase 7D S2/S3 in the demo require an NVIDIA GPU, CUDA-capable PyTorch and CUDA Graph support. Launch with `python -m gomoku_ai --device cuda` after following [PyTorch's CUDA installation guidance](https://pytorch.org/get-started/locally/). The server listens on loopback only. Use `--port` or `--models` to select a different local port or model directory.

The desktop demo runs with `python -m experiments.exp_004_gomoku.demo` and requires a Python installation with Tkinter.

## Rules and architecture

Black plays first. Five or more consecutive stones win. The board supports reversible moves, immutable search snapshots, full legal-action masking, and D4 symmetry for training and evaluation. Values use the current player's perspective, with negation at each turn in a zero-sum backup.

| Component | Responsibility |
| --- | --- |
| [Board and policy contracts](experiments/exp_004_gomoku/core) | Rules, snapshots, symmetry and decision interface |
| [Classical search](experiments/exp_004_gomoku/phase_2) and [MCTS](experiments/exp_004_gomoku/phase_4) | Pattern scoring, iterative Alpha-Beta, UCT and PUCT |
| [DDQN](experiments/exp_004_gomoku/phase_3) and [AlphaZero](experiments/exp_004_gomoku/phase_5) | Legal masked temporal-difference learning, self-play and policy/value training |
| [Hybrid search](experiments/exp_004_gomoku/phase_7d) | DDQN priors, CUDA Graph inference, explicit solved states and bounded Victory by Continuous Fours |
| [Strategy registry](experiments/exp_004_gomoku/final_integration/registry.py) and [Web demo](gomoku_ai) | Shared dispatch, versioned weights, search budgets, telemetry, replay and result views |

S2 adds solved-node propagation. S3 adds a bounded root VCF search under the same move budget. A proof is checked separately against the game rules. Radius-2 candidate reduction is a heuristic and an unresolved position remains unknown. The demo distinguishes independent analysis, playing-engine recommendations, and the engine's final move.

## Selected results

| Comparison | Result |
| --- | --- |
| Phase 7D, 3 s per move with controlled opening exploration | latest S2 scored **36 wins, 4 losses** against original PV with the same weights. Paired score 90%, conditional 95% interval 80%–97.5%. |
| Fixed 512-simulation backend profiling | **3.23×** median end-to-end speedup on the measured positions for the optimized backend. |
| Incremental classical Alpha-Beta | **8.04×** measured speedup in the Phase 7D workload. |
| Final supplemental S3 vs S2 | S3 scored **20 wins, 2 draws, 18 losses** in the stochastic cohort. The study did not establish superiority or equivalence. S3 was selected for the demo because it supplies additional independently checkable tactics at comparable search cost. |
| Audited Rapfi external benchmark, 3 s per move | latest S2 scored **0–4** in Native and **1–19** in the one-sided exploration cohort. Early protocol-invalid games are excluded. |

See the [integrated report](experiments/exp_004_gomoku/final_integration/Final_Report.md), [Phase 7D raw results](experiments/exp_004_gomoku/phase_7d/results), and [S2/S3 supplemental results](experiments/exp_004_gomoku/final_integration/closure/Results.md). Exact time settings, seed blocks, game records and counts identify each cohort. Reported relative Elo does not transfer between time budgets or to human ratings.

## Reproducibility and limitations

~~~sh
python -m pytest
python scripts/verify_artifacts.py
~~~

Install `.[research]` to open the [integration notebook](experiments/exp_004_gomoku/final_integration/Final_Integration.ipynb). Historical evaluation artifacts are bundled and notebooks are exported without saved execution output. The historical training scripts are included as research code. Large recovery checkpoints, training replay buffers, and raw operator logs are outside the release. Historical models and Rapfi-dependent reruns require the exact optional artifacts recorded by the experiments. The [model card](models/README.md) describes the four checkpoints published with the portfolio release.

The experiments used a single training trajectory per main configuration and limited paired samples. Hardware affects wall-clock results. Search gains can saturate or regress as the budget increases, and the original training design did not include a TD-only continuation control. Demo W/D/L values are uncalibrated estimates. Reproduction should compare like-for-like cohorts and check the underlying records.

Algorithm references include [Monte Carlo Tree Search](https://doi.org/10.1109/TCIAIG.2012.2186810), [Double DQN](https://arxiv.org/abs/1509.06461) and [AlphaZero](https://doi.org/10.1126/science.aar6404).

## AI-assisted development

JasonRott directed the research, set the objectives and evaluation constraints, chose trade-offs, and accepted releases. OpenAI Codex assisted with implementation, debugging, experimental tooling, tests, documentation, and interface iteration. Claims in this README are grounded in saved experiment outputs and validation records. The disclosure identifies how AI contributed to the development process.

Code is MIT licensed. See [NOTICE.md](NOTICE.md) for model, data and third-party terms.
