"""Cross-check complete proof sets using a coordinate-array window oracle."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..formal_audit import Trace, windows

W=np.asarray(windows(15)[0],dtype=int)


def threats(lanes, side):
    active=(np.count_nonzero(lanes==side,axis=1)==4)&(np.count_nonzero(lanes==0,axis=1)==1)
    return set(W[active][lanes[active]==0])


def bounded_three(cells, side, existence=False):
    lanes=cells[W]
    wins=threats(lanes,side)
    if existence and wins:
        return True
    enemy=threats(lanes,-side)
    if len(enemy)>1:
        return wins
    # Existing wins survive except when played on, which already ends the game.
    if len(wins)>1:
        return wins | (enemy or set(np.flatnonzero(cells==0)))
    viable=np.flatnonzero((np.count_nonzero(lanes==side,axis=1)==3)&(np.count_nonzero(lanes==0,axis=1)==2))
    new={}
    for i in viable:
        a,b=W[i][lanes[i]==0]
        new.setdefault(a,set()).add(b)
        new.setdefault(b,set()).add(a)
    result=set(wins)
    for a in (enemy or set(new)):
        if len((wins | new.get(a,set()))-{a})>=2:
            if existence:
                return True
            result.add(a)
    return result


def bounded_five(cells, side):
    remaining=np.flatnonzero(cells==0)
    result=set()
    for a in remaining:
        cells[a]=side
        lanes=cells[W]
        won=any(np.all(lanes==side,axis=1))
        attack,defense=threats(lanes,side),threats(lanes,-side)
        if won:
            result.add(a)
        elif not defense:
            if len(attack)>=2:
                result.add(a)
            else:
                replies=attack or [b for b in remaining if b!=a]
                if replies:
                    for b in replies:
                        cells[b]=-side
                        survives=bounded_three(cells,side,existence=True)
                        cells[b]=0
                        if not survives:
                            break
                    else:
                        result.add(a)
        cells[a]=0
    return result


def run(casefile, output):
    cases=json.loads(casefile.read_text(encoding="utf-8"))["cases"]
    start=perf_counter()
    results={}
    for name,row in cases.items():
        if row["suite"]!="new":
            continue
        trace=Trace()
        for a in row["moves"]:
            trace.place(a)
        assert trace.winner is None and not trace.targets[1] and not trace.targets[-1]
        cells=np.asarray(trace.cells,dtype=np.int8)
        side=trace.side
        if row["goal"]=="necessary_defense":
            certified=set()
            for a in np.flatnonzero(cells==0):
                cells[a]=side
                if not bounded_three(cells,-side,existence=True):
                    certified.add(a)
                cells[a]=0
        elif row["horizon"]==3:
            certified=bounded_three(cells,side)
        else:
            assert not bounded_three(cells,side)
            certified=bounded_five(cells,side)
        if certified!=set(row["correct"]):
            raise ValueError(f"Independent proof set differs for {name}: {certified} != {row['correct']}")
        results[name]=sorted(map(int,certified))
        print(f"{name}: {len(certified)} independently certified actions",flush=True)
    output.write_text(json.dumps(dict(cases=results,seconds=perf_counter()-start),indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("cases","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    run(args.cases,args.output)


if __name__=="__main__":
    main()
