"""Small reproducible search benchmark, no tournament."""
import argparse
import csv
import json
from pathlib import Path
import platform

from ..core.board import Board, HASH_SEED
from .patterns import WEIGHTS
from .search import Config, alpha_beta

RESULTS = Path(__file__).parent/"results"
POSITIONS = {
    "quiet": [(7,7),(7,8),(8,8),(6,6),(8,7),(7,6)],
    "middle": [(7,7),(7,8),(8,8),(6,6),(8,7),(7,6),(9,8),(6,7),(8,5),(9,6)],
    "direct_win": [(7,5),(8,5),(7,6),(8,6),(7,7),(8,7),(7,8),(9,9)],
}


def run(budgets):
    for name,moves in POSITIONS.items():
        board=Board()
        for r,c in moves:
            board.make(r*15+c)
        state=board.snapshot()
        for limit in budgets:
            result=alpha_beta(state,state.legal_actions(),Config(depth=8,nodes=limit,seconds=None),None)
            yield dict(position=name,budget=limit,action=result.action,
                       **{k:v for k,v in result.diagnostics.items()
                          if k not in ("candidates","patterns","opponent_patterns")})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    budgets=[100] if args.pilot else [1000,10000]
    rows=list(run(budgets))
    for row in rows:
        print(row,flush=True)
    if not args.pilot:
        RESULTS.mkdir(exist_ok=True)
        with (RESULTS/"search.csv").open("w",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (RESULTS/"config.json").write_text(json.dumps(
            dict(python=platform.python_version(),size=15,positions=POSITIONS,hash_seed=HASH_SEED,
                 trajectory_test_seed=404,depth=8,budgets=budgets,radius=2,tt_size=4096,seconds=None,weights=WEIGHTS),
            indent=2)+"\n",encoding="utf8")
