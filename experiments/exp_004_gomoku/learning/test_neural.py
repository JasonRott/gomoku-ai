"""Keep PyTorch's native runtime out of the legacy regression process."""
from pathlib import Path
import subprocess
import sys


def test_neural_checks():
    root=Path(__file__).resolve().parents[1]
    runner="import torch, sys; torch.set_num_threads(2); import pytest; sys.exit(pytest.main(sys.argv[1:]))"
    result=subprocess.run([sys.executable,"-c",runner,"-q","--import-mode=importlib",
                           str(root/"phase_3/neural_checks.py"),str(root/"phase_5/neural_checks.py"),
                           str(root/"phase_3/enhanced/checks.py")],
                          capture_output=True,text=True,timeout=90)
    assert result.returncode==0, result.stdout+result.stderr
