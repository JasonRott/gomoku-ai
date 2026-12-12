"""Progressive frozen DDQN–MCTS integration, match and throughput pilot."""
import argparse
import csv
import json
import logging
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ..learning.checkpoints import load_model
from ..learning.neural import device_for
from ..phase_3.enhanced.runtime import lock, verify
from ..phase_4a.pilot import run_units, write_csv
from ..phase_5.batched import puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_5.enhanced.experiment import TEACHER, TEACHER_SHA
from ..phase_5.formal_eval import drive_requests, tagged
from ..phase_5.search_effectiveness.fixed import details, load_frozen
from .evaluator import DDQNInference, VARIANTS, ddqn_outputs


PHASE=Path(__file__).resolve().parents[1]
CASES=PHASE/"phase_5/results/search_effectiveness/cases.json"
BUDGETS=(128,512,1024,2048)
SEED=704231
RAW="Raw DDQN"


def dump(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")


def frozen(root):
    device=device_for("cuda")
    az,meta=load_frozen(root,device)
    teacher=verify(TEACHER.with_name("transition_1000000.json"))
    if teacher["sha256"][TEACHER.name]!=TEACHER_SHA:
        raise ValueError("Expected verified Enhanced DDQN 1M")
    net,_=load_model(TEACHER,"ddqn",device)
    model=az["2400"]
    return model,net,dict(az=meta["2400"],ddqn=teacher,device=torch.cuda.get_device_name(device),
                          driver_cuda=torch.version.cuda,torch=str(torch.__version__))


def evaluators(az,ddqn):
    result={"AZ-PV":az}
    for variant in VARIANTS[1:]:
        result[variant]=DDQNInference(ddqn,variant,value_model=az.model if variant=="DDQN-P" else None)
    return result


def fixed_worker(key, name, case, state, budgets, baseline):
    p,v,seconds,raw_action=baseline
    legal=state.legal_actions()
    probs=dict(zip(legal,map(float,p),strict=True))
    snapshots={}
    if key!=RAW:
        result=yield from tagged(puct_requests(state,np.random.default_rng(SEED),simulations=max(budgets),
                                    enhanced=True,checkpoints=budgets[:-1],observe=snapshots.__setitem__,
                                    collect_metrics=True,detailed=True),key)
        snapshots[budgets[-1]]=result
        if not result.diagnostics["simulations"]:
            snapshots=dict.fromkeys(budgets,result)
    else:
        snapshots[0]=None
    rows=[]
    for budget in budgets:
        decision=snapshots[budget]
        row=details("frozen",case,state,"raw" if key==RAW else key,budget,decision,probs,raw_action,v,seconds,"phase7a")
        targets=case["correct"]
        if decision is None:
            mass=sum(probs[a] for a in targets)
        else:
            d=decision.diagnostics
            mass=(sum(d["visits"].get(a,0) for a in targets)/d["simulations"] if d["simulations"] else
                  sum(d["probabilities"].get(a,0) for a in targets))
        exact=case.get("exact",1 if case["goal"]=="forced_win" else None)
        estimate=v if decision is None else row["root_value"]
        row["raw_ddqn_value"]=row.pop("network_value")
        rows.append(dict(case_id=name,variant=key,exact=exact,mass=mass if targets else None,
                         value_sq_error=(estimate-exact)**2 if exact is not None and estimate is not None else None,**row))
    return rows


def fixed_group(models,key,budgets,positions,baseline):
    jobs=[fixed_worker(key,name,case,reconstruct(case["moves"]),budgets,baseline[name]) for name,case in positions]
    return [row for rows in drive_requests(jobs,models) for row in rows]


def run_fixed(work, db, models, ddqn, cases):
    positions=list(cases.items())
    baseline={}
    for offset in range(0,len(positions),20):
        entries=positions[offset:offset+20]
        xs=[reconstruct(r["moves"]) for _,r in entries]
        start=perf_counter()
        q,_=models["DDQN-PV"].raw(xs)
        elapsed=(perf_counter()-start)/len(xs)
        for ((name,_),s,row) in zip(entries,xs,q,strict=True):
            legal=s.legal_actions()
            p,v=ddqn_outputs(row,legal,legal,.2)
            values=row[list(legal)]
            action=int(np.random.default_rng(SEED).choice(np.asarray(legal)[values==values.max()]))
            baseline[name]=p,v,elapsed,action
    started=perf_counter()
    plan=[(v,(models,v,(0,) if v==RAW else BUDGETS,positions,baseline)) for v in (*VARIANTS,RAW)]
    result=run_units(db,"fixed",plan,fixed_group)
    rows=[r for group in result for r in group]
    ddqn_variants=VARIANTS[1:]
    def performance(variant):
        sample=[r for r in rows if r["variant"]==variant and r["budget"] in (512,1024,2048) and r["correct"] is not None]
        return sum(r["correct"] for r in sample),-float(np.mean([r["neural_evals"] for r in sample]))
    picked=sorted(ddqn_variants,key=performance,reverse=True)[:2]
    probes=[(name,c) for name,c in positions if name in
            ("forced5_01","forced5_02","forced5_03","defense_01","defense_02","defense_03","quiet_01","quiet_03")]
    trials=[]
    for variant in picked:
        for temp in (.1,.2,.5):
            name=f"{variant} tau={temp:g}"
            models[name]=DDQNInference(ddqn,variant,temp,models["AZ-PV"].model if variant=="DDQN-P" else None)
            trials.append((name,(models,name,(512,1024),probes,baseline)))
    temp=run_units(db,"temperature",trials,fixed_group)
    write_csv(work/"fixed.csv",rows)
    write_csv(work/"temperature.csv",[r for group in temp for r in group])
    return dict(shortlist=picked,temperature_variants=picked,seconds=perf_counter()-started,
                screening_scores={v:performance(v) for v in ddqn_variants})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("tmp/exp004_phase5"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--fixed-only",action="store_true")
    cli.add_argument("--supplement-only",action="store_true")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    with lock(args.output/".pilot.lock"), sqlite3.connect(args.output/"pilot.sqlite3") as db:
        az,ddqn,manifests=frozen(args.root)
        models=evaluators(az,ddqn)
        all_cases=json.loads(CASES.read_text(encoding="utf-8"))["cases"]
        cases={k:r for k,r in all_cases.items() if r["suite"]=="new" and (r["correct"] or k in ("quiet_01","quiet_03","quiet_04"))}
        history=PHASE/"phase_5/results/historical_audit/fixed.csv"
        with history.open(encoding="utf-8",newline="") as source:
            for r in csv.DictReader(source):
                if r["exact"]=="-1" and r["method"]=="archive":
                    cases["history_"+r["id"]]=dict(moves=json.loads(r["moves"]),suite="historical",
                        family="forced_loss",goal="forced_loss",horizon=4,color=int(r["side"]),correct=[],exact=-1)
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        config=dict(seed=SEED,models=manifests,fixed_names=list(cases),budgets=BUDGETS,temperature=.2,
                    cpuct=1.5,radius=2,noise=False,temperature_sampling=False,pattern_guidance=False)
        setup=args.output/"config.json"
        if setup.exists() and json.loads(setup.read_text(encoding="utf-8"))!=json.loads(json.dumps(config)):
            raise ValueError("Pilot inputs differ")
        dump(setup,config)
        if args.supplement_only:
            from .games import supplement
            supplement(args.output,db,models,ddqn)
            return
        result=run_fixed(args.output,db,models,ddqn,cases)
        dump(args.output/"fixed_run.json",result)
        if not args.fixed_only:
            from .games import run
            run(args.output,db,models,ddqn,result)


if __name__=="__main__":
    main()
