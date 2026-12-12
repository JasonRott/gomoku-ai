# Release validation

The standalone build was installed into a new Python 3.12 virtual environment on Windows. The CPU verification used PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1 and NiceGUI 4.2.0. A wheel installation was checked with pip check. The installed app was started from a separate temporary directory, with no source repository on PYTHONPATH.

- 239 Gomoku tests passed. Five CUDA-only tests were skipped on the CPU build.
- The browser smoke test exercised sign-in, Human H8, a CPU reply, Replay, game cleanup and the Research dashboard. It passed both with and without model assets.
- All four release checkpoints passed SHA-256, metadata and CPU-loading checks. The release verification script replayed 262 final-tournament, 160 Phase 7D and 44 supplemental games.
- Model-free play uses Pattern Heuristic by default. Missing checkpoints are marked unavailable. CUDA Graph performance figures are historical and belong to the labeled Phase 7D hardware and configurations.
- This release does not include external Rapfi executables or networks, private deployment settings, full resume checkpoints, or saved notebook outputs.

## Repeat the checks

Install the test and web extras as described in the [README](../README.md), then run:

~~~sh
python -m pip check
python -m pytest
python scripts/verify_artifacts.py
python scripts/browser_smoke.py --browser PATH_TO_CHROMIUM
python scripts/browser_smoke.py --browser PATH_TO_CHROMIUM --models models
~~~

The artifact verifier requires the four model files from the release plus the checked-in manifest. The browser smoke test launches a temporary loopback server and a fresh browser profile. Use the --port option if its default port is already in use.
