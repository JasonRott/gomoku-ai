# Model card

Models play 15×15 freestyle Gomoku, with both colors represented from the current player's perspective. See [manifest.json](manifest.json) for exact hashes and byte sizes. Original model assets associated with this version are covered by the [MIT License](../LICENSE). They are separately downloadable and optional for the CPU classical demo.

| File | Provenance | Use |
| --- | --- | --- |
| ddqn-enhanced.model.pt | Phase 3 Enhanced DDQN, approximately one million transitions | Raw or tactical DDQN baseline, Hybrid initialization |
| az-2400.model.pt | Phase 5 Enhanced AlphaZero, 2,400 games following expert warm-start | Raw policy, PUCT, Neural Alpha-Beta |
| t31701.model.pt | Phase 7 DDQN checkpoint, 31,701 transitions | Historical Hybrid reference and S2/S3 |
| latest.model.pt | End of the Phase 7 eight-hour DDQN run | Raw + Tactical, P0/PV, CUDA Graph S2/S3 |

These weights were trained on project-generated game states and synthetic or self-play data. They do not establish human Elo, optimal play, or generalization to other rule sets. Neural Q-values and search Q-values are not calibrated win probabilities. Only independently checked certificates are reported as proven. Historical checkpoints not listed here are represented in archived results and are unavailable unless their exact verified files are supplied.

Download the files you need from [Releases](https://github.com/JasonRott/gomoku-ai/releases), put them in this directory, and run the demo from the repository root, or pass --models PATH. Keep the included ddqn-enhanced.json with the legacy Enhanced DDQN adapter. The loader checks the pinned SHA-256 and uses PyTorch's weights-only loading.
