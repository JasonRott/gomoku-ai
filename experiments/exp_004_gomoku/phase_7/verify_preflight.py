"""Independently compare interrupted and uninterrupted GPU preflight runs."""
import argparse
import json
from pathlib import Path

import torch

from ..phase_3.enhanced.runtime import verify
from ..phase_5.enhanced.experiment import TEACHER
from ..phase_5.formal_audit import Trace


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load(path):
    return torch.load(path,map_location="cpu",weights_only=False)


def equal(a,b):
    if isinstance(a,torch.Tensor):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for left,right in zip(a,b,strict=True):
            equal(left,right)
    else:
        assert a==b


def check(resumed,control):
    stats=verify(resumed/"latest.json")["metadata"]["stats"]
    other=verify(control/"latest.json")["metadata"]["stats"]
    for k in ("rounds","games","transitions","updates","version","credit"):
        assert stats[k]==other[k]
    first=load(resumed/"recovery_0.resume.pt")
    baseline=torch.load(TEACHER,map_location="cpu",weights_only=True)
    equal(first["model"],baseline["model"])
    equal(first["model"],first["target"])
    assert not first["optimizer"]["state"] and not first["replay"].items
    a,b=(load(d/"latest.resume.pt") for d in (resumed,control))
    for k in ("model","target","optimizer","cpu_rng","cuda_rng"):
        equal(a[k],b[k])
    for k in ("streams","pool","fingerprints","trajectories"):
        equal(a["extension"][k],b["extension"][k])
    assert a["replay"].items==b["replay"].items and a["replay"].cursor==b["replay"].cursor
    rounds=jsonl(resumed/"training.jsonl")
    assert len(rounds)==2 and rounds[0]["round_updates"]>0 and rounds[1]["round_updates"]>0
    assert any(t["policy_evidence_fraction"]>0 for t in rounds)
    assert stats["updates"]==(stats["transitions"]-32)//4
    assert not all(torch.equal(p,a["model"][k]) for k,p in first["model"].items())
    assert not all(torch.equal(p,a["target"][k]) for k,p in first["target"].items())
    rows=jsonl(resumed/"games.jsonl")
    assert rows==jsonl(control/"games.jsonl")
    assert len(rows)==40
    plies=0
    for i,row in enumerate(rows,1):
        trace=Trace()
        opening=row["opening"]["moves"]
        assert row["game_index"]==i and row["moves"][:len(opening)]==opening
        for action in opening:
            trace.place(action)
        for action,move in zip(row["moves"][len(opening):],row["decisions"],strict=True):
            assert trace.winner is None and trace.side==move["side"] and trace.ply==move["ply"]
            if move["source"]=="search_evidence":
                assert move["actor"]=="current" and move["evidence"] and move["simulations"]==8
            trace.place(action)
            plies+=1
        assert trace.winner==row["winner"]
    assert plies==stats["transitions"]
    print(f"Verified {len(rows)} complete games, {plies} replay transitions, {stats['updates']} updates; "
          "frozen initialization and resumed model/target/optimizer/replay/RNG exactly match.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("resumed","control"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    check(args.resumed,args.control)


if __name__=="__main__":
    main()
