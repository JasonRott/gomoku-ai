"""Isolate PyTorch's native runtime from NumPy/SciPy on Windows."""
from pathlib import Path
import subprocess
import sys


def test_context_pilot_checks():
    checks = Path(__file__).with_name("pilot_checks.py")
    enhanced = checks.parent/"enhanced/checks.py"
    budget = checks.parent/"search_effectiveness/checks.py"
    runner = "import torch, sys; torch.set_num_threads(2); import pytest; sys.exit(pytest.main(sys.argv[1:]))"
    result = subprocess.run([sys.executable, "-c", runner, "-q", "--import-mode=importlib", str(checks), str(enhanced), str(budget)],
                            text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
