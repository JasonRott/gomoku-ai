"""Measure training-policy costs and summarize an existing Enhanced 10k pilot."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ...learning.checkpoints import load_model
from ...learning.neural import device_for
from ...phase_2.benchmark import POSITIONS
from ...phase_2.search import alpha_beta
from ...phase_6.evaluate import write
from ..ddqn import policy
from ..diagnostics import replay
from .behavior import MIX,classical,schedules,settings


def measure(net,seed=404,repeats=5,temperature=50.):
    rng=np.random.default_rng(seed)
    rows=[]
    for name,moves in {"opening":[],"scattered":[(2,2),(4,10),(7,9),(9,4)],**POSITIONS}.items():
        state=replay([r*15+c for r,c in moves]).snapshot()
        legal=state.legal_actions()
        policy(net,state,legal,rng)
        for label in ("Random","Tactical","Pattern","Alpha-Beta/200","Alpha-Beta/500","Historical","Greedy"):
            now=perf_counter()
            for _ in range(repeats):
                if label.startswith("Alpha-Beta"):
                    alpha_beta(state,legal,settings(int(label.split("/")[1])),rng)
                elif label in ("Greedy","Historical"):
                    policy(net,state,legal,rng,.05 if label=="Historical" else 0.)
                else:
                    classical(label,state,rng,temperature)
            elapsed=perf_counter()-now
            rows.append(dict(position=name,policy=label,repeats=repeats,seed=seed,
                             mean_seconds=elapsed/repeats))
    return rows


def estimate_time(profiles,pilot):
    # Use observed pilot rates for sampled policies. Profile supplies costs absent in Stage A.
    final=pilot[-1]
    before=next(row for row in reversed(pilot) if row["updates"]==0)
    timings=final["policy_seconds"]
    calls=final["policy_calls"]
    historical=float(np.mean([r["mean_seconds"] for r in profiles if r["policy"]=="Historical"]))
    seconds={k:timings[k]/calls[k] for k in calls}
    base_per_ply=(before["wall_seconds"]-sum(before["policy_seconds"].values()))/before["transitions"]
    update_seconds=(final["wall_seconds"]-sum(timings.values())-
                    base_per_ply*final["transitions"])/final["updates"]
    stages=[]
    for label,lo,hi in (("A",0,100000),("B",100000,300000),("C",300000,1000000)):
        random,tactical,pattern,ab,past,current=MIX[label]
        learner_cost=[]
        for t in range(lo,hi,1000):
            eps,rho=schedules(t+500)
            learner_cost.append((1-eps)*seconds["Current/Greedy"]+
                                eps*rho*seconds["Current/Guided"]+
                                eps*(1-rho)*seconds["Current/Random"])
        ply_seconds=(1+current)/2*np.mean(learner_cost)+(
            random*seconds["Random"]+tactical*seconds["Tactical"]+
            pattern*seconds["Pattern"]+ab*seconds["Alpha-Beta"]+past*historical)/2
        updates=(hi-max(5000,lo))/4
        total=(hi-lo)*(base_per_ply+ply_seconds)+updates*max(0,update_seconds)
        stages.append(dict(stage=label,transitions=hi-lo,policy_seconds_per_ply=ply_seconds,
                           training_hours=total/3600))
    return stages,base_per_ply,update_seconds


def run(folder,output,device):
    output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((folder/"latest.json").read_text(encoding="utf8"))
    net,meta=load_model(folder/"latest.model.pt","ddqn",device)
    torch.set_num_threads(2)
    rows=[json.loads(line) for line in (folder/"training.jsonl").read_text(encoding="utf8").splitlines()]
    last=rows[-1]
    profiles=measure(net)
    write(output/"policy_profile.csv",profiles)
    cases=[]
    total=sum(last["policy_seconds"].values())
    for k,v in sorted(last["policy_calls"].items()):
        t=last["policy_seconds"][k]
        cases.append(dict(policy=k,calls=v,mean_ms=t*1000/v,seconds=t,policy_time_share=t/total,
                          wall_time_share=t/last["wall_seconds"]))
    write(output/"pilot_policy_cost.csv",cases)
    stages,base,updates=estimate_time(profiles,rows)
    write(output/"time_projection.csv",stages)
    write(output/"pilot_curve.csv",[{k:row[k] for k in ("games","transitions","updates","loss",
         "epsilon_next","guidance_next","wall_seconds","gpu_peak_bytes")} for row in rows])
    result=dict(final=last,sha256=manifest["sha256"],model=meta,device=str(device),
                hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
                base_seconds_per_ply=base,seconds_per_update=updates,
                projected_hours=sum(row["training_hours"] for row in stages),
                profile=dict(seed=404,repeats=5,temperature=50.,node_budgets=[200,500],depth=4))
    (output/"pilot_summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="auto")
    args=parser.parse_args()
    run(args.pilot,args.output,device_for(args.device))
