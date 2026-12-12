"""Historical opening perturbations and their exact D4/tactical equivalence."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..final_integration.registry import PHASE
from ..phase_4a.pilot import write_csv
from ..phase_5.batched import drive, puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_5.formal_audit import Trace
from ..phase_5.search_effectiveness.solver import Solver, from_moves
from ..phase_7b.experiment import read, write
from .validation import inference


def transform(action, symmetry):
    row,col = divmod(action,15)
    if symmetry & 1:
        row,col = col,row
    if symmetry & 2:
        row = 14-row
    if symmetry & 4:
        col = 14-col
    return 15*row+col


def d4(sequence):
    return min(tuple(transform(a,symmetry) for a in sequence) for symmetry in range(8))


def counterwin(prefix, action):
    trace = Trace()
    for move in (*prefix,action):
        trace.place(move)
    if trace.winner is not None:
        return False
    black,white = from_moves((*prefix,action))
    own,enemy = (black,white) if trace.side==1 else (white,black)
    return Solver().attack(own,enemy,3)


def indexed_history(moves):
    """Simulate the pinned getPosition colour inference and injected passes."""
    original_side = 1 if len(moves)%2 == 0 else -1
    marked = {a:1 if i%2 == 0 else -1 for i,a in enumerate(moves)}
    order = sorted(marked)
    if not order:
        return dict(passes=0,apparent_player=1,colour_swap=False)
    first = marked[order[0]]
    internal = 1
    passes = 0
    for action in order:
        target = first*marked[action]
        if internal != target:
            passes += 1
            internal = -internal
        internal = -internal
    return dict(passes=passes,apparent_player=first*internal,
                colour_swap=first != 1,wrong_to_move=first*internal != original_side)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    src = PHASE/"phase_7c/results"
    with (src/"games.csv").open(encoding="utf-8",newline="") as f:
        games = {r["game"]:{**r,"moves":json.loads(r["moves"])} for r in csv.DictReader(f)}
    with (src/"decisions.csv").open(encoding="utf-8",newline="") as f:
        decisions = list(csv.DictReader(f))
    rows = []
    replacements = defaultdict(int)
    group = defaultdict(list)
    checked = defaultdict(int)
    for r in decisions:
        g = games[r["game"]]
        seats = sorted((g["black"],g["white"]))
        if g["cohort"]!="Stochastic" or not 725100<=int(g["seed"])<725300 or seats not in (
                ["latest-p0","latest-pv"],["t31701-p0","t31701-pv"]):
            continue
        ply = int(r["ply"])
        if ply >= 6:
            continue
        if ply == 0:
            group[tuple(seats),d4(g["moves"][:6])].append(int(g["winner"]))
        actual,native = int(r["action"]),int(r["native_action"])
        prefix = g["moves"][:ply]
        change = actual != native
        policy = r["policy"]
        replacements[policy] += change
        row = dict(game=r["game"],seed=g["seed"],policy=policy,ply=ply,winner=int(g["winner"]),
                   action=actual,native=native,changed=change,
                   d4_equivalent=d4((*prefix,actual))==d4((*prefix,native)),
                   opponent_forced3=counterwin(prefix,actual) if change else None,
                   native_opponent_forced3=counterwin(prefix,native) if change else None,
                   prior_native=None,prior_sampled=None,visits_native=None,visits_sampled=None,
                   q_native=None,q_sampled=None,diagnostic_rerun=False)
        if change and checked[policy]<5:
            model,form = policy.rsplit("-",1)
            state = reconstruct(prefix)
            n = min(4096,max(1,int(r["simulations"] or 1)))
            m = drive(puct_requests(state,np.random.default_rng(744800+ply),simulations=n,enhanced=True),
                      inference(model,"baseline",form=="pv")).diagnostics
            row.update(prior_native=m["probabilities"].get(native),prior_sampled=m["probabilities"].get(actual),
                       visits_native=m["visits"].get(native),visits_sampled=m["visits"].get(actual),
                       q_native=m["q_values"].get(native),q_sampled=m["q_values"].get(actual),diagnostic_rerun=True)
            checked[policy] += 1
        rows.append(row)
    write_csv(out/"opening_audit.csv",rows)
    write_csv(out/"opening_prefixes.csv",[dict(left=seats[0],right=seats[1],d4_prefix=list(prefix),
                                               count=len(others),black_wins=others.count(1),
                                               white_wins=others.count(-1),draws=others.count(0))
                                          for (seats,prefix),others in group.items()])
    historic = defaultdict(list)
    for d in decisions:
        if d["policy"]=="rapfi":
            game = games[d["game"]]
            old = indexed_history(game["moves"][:int(d["ply"])])
            historic[d["game"]].append(old)
    write_csv(out/"rapfi_history_status.csv",[
        dict(game=game,rapfi_turns=len(records),pass_injection=sum(r["passes"]>0 for r in records),
             wrong_apparent_side=sum(r.get("wrong_to_move",False) for r in records),
             flipped_colours=sum(r["colour_swap"] for r in records),
             status="Invalid for external strength" if any(r["passes"] or r["colour_swap"] for r in records) else "Unverified")
        for game,records in historic.items()
    ])
    write(out/"opening_summary.json",dict(replacements=dict(replacements),diagnostics=dict(checked),
                                           d4_equivalent_changes=sum(r["changed"] and r["d4_equivalent"] for r in rows),
                                           introduced_forced3=sum(r["opponent_forced3"] and not r["native_opponent_forced3"]
                                                                  for r in rows if r["changed"]),
                                           rows=len(rows),d4_prefixes=len(group),repeated_prefixes=sum(len(v)>1 for v in group.values()),
                                           repeated_consistent=sum(len(v)>1 and len(set(v))==1 for v in group.values()),
                                           diagnostic_caveat="Historical decision stats unavailable. Reruns use recorded search count (capped at 4096) and new fixed seeds."))


if __name__ == "__main__":
    main()
