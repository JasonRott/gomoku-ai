"""Fixed-game-state UCT pilot."""
from pathlib import Path
import csv
import json
import platform

import numpy as np

from ..core.board import Board
from ..phase_2.benchmark import POSITIONS
from .mcts import search


def main():
    output=Path(__file__).parent/"results"
    output.mkdir(exist_ok=True)
    rows=[]
    for j,(name,moves) in enumerate(POSITIONS.items()):
        board=Board()
        for r,c in moves:
            board.make(r*15+c)
        for budget in (64,256,1024):
            result=search(board.snapshot(),np.random.default_rng(404+j),simulations=budget)
            rows.append(dict(position=name,seed=404+j,budget=budget,action=result.action,
                             seconds=result.diagnostics["seconds"],completed=result.diagnostics["simulations"]))
    with (output/"pilot.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/"config.json").write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
                                       positions=POSITIONS,budgets=[64,256,1024],c="sqrt(2)"),
                                       indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
