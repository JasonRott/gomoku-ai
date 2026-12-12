"""Versioned, D4-disjoint fixed evaluation data with bounded proof labels."""
import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..curriculum import canonical, reconstruct
from ..enhanced.experiment import RESULTS, excluded_states
from ..formal_audit import Trace
from ..formal_cases import fixed_cases
from .solver import SIZE, Solver, from_moves, shape_axes

SEED = 527201
COUNTS = dict(forced3=8, forced5=8, defense=8, double_three=4, four_three=4, composite=4, quiet=4)
SHAPES = {
    "forced3": [(0,-2),(0,-1),(0,0)],
    "forced5": [(0,-2),(0,-1),(-2,0),(-1,0)],
    "defense": [(0,-2),(0,-1),(0,1),(-2,0),(-1,0),(1,0)],
    "double_three": [(0,-1),(0,1),(-1,0),(1,0)],
    "four_three": [(0,-2),(0,-1),(0,1),(-1,0),(1,0)],
    "composite": [(0,-1),(0,1),(-1,0),(1,0),(-1,-1),(1,1)],
    "quiet": [],
}


def reserved(root):
    keys = set(excluded_states())
    expert_path = RESULTS/"enhanced/expert_positions.jsonl.gz"
    with gzip.open(expert_path,"rt",encoding="utf-8") as stream:
        for line in stream:
            keys.add(canonical(reconstruct(json.loads(line)["moves"])))
    for path in (root/"enhanced_az/formal/games.jsonl", root/"enhanced_az/pilot/games.jsonl",
                 root/"formal_4000/games.jsonl",root/"pilot/games.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                moves = json.loads(line)["opening"]["moves"]
                if moves:
                    keys.add(canonical(reconstruct(moves)))
    return keys


def template(rng, family, side, edge):
    symmetry = int(rng.integers(8))

    def transform(dr,dc):
        if symmetry & 1:
            dr,dc = dc,dr
        return (-dr if symmetry & 2 else dr, -dc if symmetry & 4 else dc)

    offsets = [transform(*x) for x in SHAPES[family]]
    row,col = map(int,rng.integers(2,13,size=2))
    if edge:
        if symmetry & 1:
            col = int(rng.choice((0,1,2,12,13,14)))
        else:
            row = int(rng.choice((0,1,2,12,13,14)))
    coordinates = [(row+dr,col+dc) for dr,dc in offsets]
    if not all(0 <= r < SIZE and 0 <= c < SIZE for r,c in coordinates):
        return None
    motif = [r*SIZE+c for r,c in coordinates]
    owner = -side if family == "defense" else side
    marks = {1:[], -1:[]}
    marks[owner] = motif
    n = int(rng.integers(6,12))
    pool = [i for i in range(225) if max(abs(i//SIZE-row),abs(i%SIZE-col)) > 4]
    filler = iter(map(int,rng.choice(pool,2*n+int(side == -1)-len(motif),replace=False)))
    for tone in (1,-1):
        marks[tone].extend(next(filler) for _ in range(n+int(tone==1 and side==-1)-len(marks[tone])))
        rng.shuffle(marks[tone])
    moves = [marks[1 if i%2==0 else -1][i//2] for i in range(2*n+int(side == -1))]
    return moves, row*SIZE+col


def prove(moves, family):
    trace = Trace()
    for action in moves:
        trace.place(action)
    if trace.winner is not None or trace.targets[1] or trace.targets[-1]:
        return None
    black,white = from_moves(moves)
    own,enemy = (black,white) if trace.side==1 else (white,black)
    solver = Solver()
    if family == "defense":
        answer = solver.short_defenses(own,enemy)
        if len(answer) != 1:
            return None
        goal, horizon = "necessary_defense", 4
    else:
        answer = [a.bit_length()-1 for a in solver.root_actions(own,enemy,3)]
        horizon = 3
        if not answer and family != "forced3":
            answer = [a.bit_length()-1 for a in solver.root_actions(own,enemy,5)]
            horizon = 5
        if ((family=="forced3" and not answer) or (family=="forced5" and (not answer or horizon != 5))
                or (family=="quiet" and answer)):
            return None
        goal = "forced_win" if answer else "unknown"
    return dict(goal=goal,horizon=horizon,correct=answer,explicit_replies=solver.explicit_replies,
                proven_pruned_replies=solver.pruned_replies), (own,enemy)


def generate(root, output):
    excluded = reserved(root)
    initial_excluded = len(excluded)
    rng = np.random.default_rng(SEED)
    report = {}
    start = perf_counter()
    reference = json.loads((RESULTS/"enhanced/evaluation_config.json").read_text(encoding="utf-8"))
    for name,moves in fixed_cases().items():
        wins, attacks = reference["labels"][name]
        goal = "immediate_win" if wins else "immediate_defense" if len(attacks)==1 else "forced_loss" if attacks else "unknown"
        report[name] = dict(suite="historical",family=goal,moves=list(moves),color=1 if len(moves)%2==0 else -1,
                            goal=goal,horizon=1 if wins else 2 if attacks else None,
                            correct=wins or (attacks if len(attacks)==1 else []), threats=attacks)
    for family,count in COUNTS.items():
        for index in range(count):
            side = 1 if index % 2 == 0 else -1
            for attempt in range(400):
                candidate = template(rng,family,side,edge=index%4>=2)
                if candidate is None:
                    continue
                moves,pivot = candidate
                try:
                    key = canonical(reconstruct(moves))
                except ValueError:
                    continue
                if key in excluded:
                    continue
                result = prove(moves,family)
                if result is None:
                    continue
                proof,(own,enemy) = result
                threes,fours = shape_axes(own,enemy,pivot)
                if (family=="double_three" and threes<2 or family=="four_three" and (not fours or not threes)
                        or family=="composite" and threes+fours<3):
                    continue
                excluded.add(key)
                row,col=divmod(pivot,SIZE)
                name=f"{family}_{index+1:02}"
                report[name]=dict(suite="new",family=family,moves=moves,color=side,pivot=pivot,
                                  edge=min(row,col,14-row,14-col)<=2,
                                  straight_threes=threes,straight_fours=fours,
                                  broken=(family in ("defense","four_three")),**proof)
                print(name,proof["goal"],proof["horizon"],len(proof["correct"]),flush=True)
                break
            else:
                raise ValueError(f"Could not establish case {family} {index}")
    data=dict(seed=SEED,d4_reserved=initial_excluded,seconds=perf_counter()-start,cases=report)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    generate(args.root,args.output)


if __name__=="__main__":
    main()
