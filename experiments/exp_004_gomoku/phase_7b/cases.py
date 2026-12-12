"""Independent, D4-disjoint Phase 7B benchmark and opening selection."""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..core.symmetry import mappings
from ..phase_5.curriculum import reconstruct
from ..phase_5.formal_audit import Trace
from ..phase_5.search_effectiveness.cases import prove, template
from ..phase_5.search_effectiveness.verify_cases import bounded_five, bounded_three


PHASE=Path(__file__).resolve().parents[1]
ARCHIVE=PHASE/"phase_5/results/search_effectiveness"
SEED=725311
WIDTH=225
BITS=tuple(tuple(1<<a for a in p) for p in mappings(15))


def prefix_keys(moves):
    black,white=[0]*8,[0]*8
    for i,a in enumerate(moves):
        totals=black if i%2==0 else white
        for j,m in enumerate(BITS):
            totals[j]|=m[a]
        yield i%2,min((b<<WIDTH)|w for b,w in zip(black,white,strict=True))


def key(moves):
    return next(reversed(list(prefix_keys(moves))),(1,0))


def reserve(run):
    found={(1,0)}
    with (run/"games.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            moves=json.loads(line)["moves"]
            found.update(prefix_keys(moves[:-1]))
    return found


def trace(moves):
    t=Trace()
    for a in moves:
        t.place(a)
    if t.winner is not None:
        raise ValueError("Benchmark root is terminal")
    return t


def direct(rng,side,defend):
    r=int(rng.integers(15))
    motif=[r*15+i for i in range(4)]
    transform=mappings(15)[int(rng.integers(8))]
    motif=[transform[a] for a in motif]
    owner=-side if defend else side
    black_count=6+int(side==-1)
    pool=[a for a in range(225) if all(max(abs(a//15-b//15),abs(a%15-b%15))>2 for b in motif)]
    filler=iter(map(int,rng.choice(pool,size=black_count+6-4,replace=False)))
    groups={1:[], -1:[]}
    groups[owner]=motif
    for p,n in ((1,black_count),(-1,6)):
        groups[p].extend(next(filler) for _ in range(n-len(groups[p])))
        rng.shuffle(groups[p])
    return [groups[1 if i%2==0 else -1][i//2] for i in range(black_count+6)]


def audit_case(moves, goal, horizon, correct):
    t=trace(moves)
    own,enemy=t.targets[t.side],t.targets[-t.side]
    value=None
    if goal=="immediate_win":
        result=set(own)
        value=1
    elif goal=="immediate_defense":
        assert not own and len(enemy)==1
        result=set(enemy)
    elif goal=="forced_loss":
        assert not own and len(enemy)>1
        result=set()
        value=-1
    else:
        cells=np.asarray(t.cells,dtype=np.int8)
        assert not own and not enemy
        if goal=="necessary_defense":
            result=set()
            for a in np.flatnonzero(cells==0):
                cells[a]=t.side
                if not bounded_three(cells,-t.side,existence=True):
                    result.add(int(a))
                cells[a]=0
        elif goal=="forced_win":
            value=1
            result=bounded_three(cells,t.side) if horizon==3 else bounded_five(cells,t.side)
            if horizon==5:
                assert not bounded_three(cells,t.side)
        else:
            result=set()
    assert set(correct)==result
    return value


def make(run):
    historical=json.loads((ARCHIVE/"cases.json").read_text(encoding="utf-8"))["cases"]
    excluded=reserve(run)
    training_keys=len(excluded)
    excluded.update(key(c["moves"]) for c in historical.values())
    rng=np.random.default_rng(SEED)
    cases={}
    for name,row in historical.items():
        if row["goal"]=="unknown":
            trace(row["moves"])
            value=None
        else:
            value=audit_case(row["moves"],row["goal"],row["horizon"],row["correct"])
        cases[name]=dict(row,proof_value=value,suite="legacy")
    counts={"immediate_win":4,"immediate_defense":4,"forced3":4,"forced5":4,"defense":4,"quiet":4}
    for family,count in counts.items():
        for i in range(count):
            side=1 if i%2==0 else -1
            for _ in range(400):
                if family.startswith("immediate"):
                    moves=direct(rng,side,family=="immediate_defense")
                    t=trace(moves)
                    own,enemy=t.targets[side],t.targets[-side]
                    if not (own if family=="immediate_win" else not own and len(enemy)==1):
                        continue
                    proof=dict(goal=family,horizon=1 if own else 2,correct=list(sorted(own or enemy)))
                else:
                    generated=template(rng,family,side,edge=i%4>=2)
                    if generated is None:
                        continue
                    moves,_=generated
                    try:
                        tested=prove(moves,family)
                    except ValueError:
                        continue
                    if tested is None:
                        continue
                    proof,_=tested
                identity=key(moves)
                if identity in excluded:
                    continue
                value=audit_case(moves,proof["goal"],proof["horizon"],proof["correct"])
                cases[f"holdout_{family}_{i+1}"]=dict(**proof,moves=moves,family=family,color=side,
                                                     proof_value=value,suite="new")
                excluded.add(identity)
                break
            else:
                raise ValueError(f"Unable to build disjoint {family}")
    return cases,dict(seed=SEED,training_d4_keys=training_keys,new_labels=dict(Counter(
        (c["goal"] if c["goal"]!="forced_win" else f'forced_{c["horizon"]}') for c in cases.values() if c["suite"]=="new")))


def openings(cases):
    rng=np.random.default_rng(SEED+20)
    used={key(c["moves"]) for c in cases.values()}
    starts={}
    def select(family):
        while True:
            if family=="Empty":
                return []
            if family=="Concentrated":
                r,c=map(int,rng.integers(4,11,2))
                pool=[15*i+j for i in range(r-3,r+4) for j in range(c-3,c+4)]
            else:
                pool=range(225)
            n=int(rng.integers(16,25)) if family=="Middle" else int(rng.integers(6,11))
            moves=list(map(int,rng.choice(pool,n,replace=False)))
            try:
                t=trace(moves)
            except ValueError:
                continue
            signature=key(moves)
            if not t.targets[1] and not t.targets[-1] and signature not in used:
                used.add(signature)
                return moves
    for lane,families in (("screen",["Concentrated","Distributed"]),
                          ("holdout",["Empty"]+["Concentrated","Distributed","Middle"]*6+["Middle"])):
        for i,family in enumerate(families):
            starts[f"{lane}_{i:02}"]=dict(moves=select(family),family=family,seed=SEED+100+len(starts))
    return starts
