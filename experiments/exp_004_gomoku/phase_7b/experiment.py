"""Frozen checkpoint screening and paired Holdout evaluation entry point."""
import argparse
from hashlib import file_digest, sha256
import json
import logging
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ..core.board import Board
from ..learning.checkpoints import load_model
from ..learning.neural import device_for
from ..phase_3.enhanced.runtime import lock
from ..phase_4a.pilot import run_units, write_csv
from ..phase_5.batched import BatchInference, enhanced_candidates, puct_requests, radius_masks, root_geometry
from ..phase_5.curriculum import reconstruct
from ..phase_5.enhanced.experiment import TEACHER, TEACHER_SHA
from ..phase_5.formal_eval import drive_requests, tagged
from ..phase_7a.evaluator import DDQNInference, ddqn_outputs
from .cases import PHASE, SEED, make, openings


FORMAL=PHASE/"phase_7/results/formal"
MODES=("raw","tactical","p0")
BUDGETS=(128,512,1024,2048,4096)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def frozen(root,az_path,device):
    archive=read(FORMAL/"checkpoint_manifest.json")
    files=[("initial",TEACHER,TEACHER_SHA,0,0.)]
    keys=sorted((k for k in archive if k.startswith("transition_")),key=lambda k:int(k.split("_")[1]))
    for k in keys+["latest"]:
        saved=archive[k]
        path=root/f"{k}.model.pt"
        if read(root/f"{k}.json")!=saved:
            raise ValueError(f"Local checkpoint metadata differs from published manifest: {k}")
        stats=saved["metadata"]["stats"]
        label=f't{stats["transitions"]}' if k!="latest" else k
        files.append((label,path,saved["sha256"][path.name],stats["transitions"],stats["active_seconds"]))
    assert len(files)==17
    models,points,seen={},[],{}
    for name,path,expected,n,active in files:
        if digest(path)!=expected:
            raise ValueError(f"Model checksum mismatch: {name}")
        net,meta=load_model(path,"ddqn",device)
        if meta["architecture"]!="global_context_v1":
            raise ValueError(f"Unexpected DDQN architecture: {name}")
        tensors=sha256()
        for param,value in net.state_dict().items():
            tensors.update(param.encode())
            tensors.update(value.cpu().contiguous().numpy().tobytes())
        identity=tensors.hexdigest()
        alias=seen.setdefault(identity,name)
        if alias==name:
            models[name]=DDQNInference(net,"DDQN-P0")
        else:
            models[name]=models[alias]
        points.append(dict(name=name,alias=alias,file=path.name,sha256=expected,weights_sha256=identity,
                           transitions=n,active_seconds=active,
                           games=0 if name=="initial" else meta["stats"]["games"],
                           updates=0 if name=="initial" else meta["stats"]["updates"],
                           version=0 if name=="initial" else meta["stats"]["version"]))
    az_record=read(PHASE/"phase_5/results/enhanced/checkpoint_manifest.json")["transition_26256"]
    sha=az_record["sha256"][az_path.name]
    if digest(az_path)!=sha:
        raise ValueError("Unexpected AZ 2400 checksum")
    models["az"]=BatchInference(load_model(az_path,"az",device)[0])
    return models,points,sha


def tactical(state):
    return enhanced_candidates(Board.from_snapshot(state),root_geometry(state,radius_masks(state.size)))


def raw_pick(q,legal,rng):
    choices=np.asarray(legal)
    values=q[choices]
    return int(rng.choice(choices[values==values.max()]))


def fixed_worker(name,case,point,state,q,budgets,search_mode,raw_seconds):
    legal=state.legal_actions()
    raw_distribution,net_value=ddqn_outputs(q,legal,legal,.2)
    raw=raw_pick(q,legal,np.random.default_rng(SEED))
    truth=set(case["correct"])
    exact=case["proof_value"]

    def row(mode,n,action,distribution,diagnostics,seconds):
        d=diagnostics
        value=d.get("exact_value") if d.get("exact_tactical_decision") else d.get("root_value")
        if mode in ("raw","tactical") and value is None:
            value=net_value
        prior=d.get("probabilities")
        visits=d.get("visits",{})
        qsearch=d.get("q_values",{})
        depths=d.get("tree_depth_distribution",{})
        firsts=[d["first_visits"][a] for a in truth if a in d.get("first_visits",{})]
        return dict(checkpoint=point,case_id=name,suite=case["suite"],goal=case["goal"],horizon=case["horizon"],
                    proof_value=exact,mode=mode,budget=n,action=int(action),raw_action=raw,
                    correct=int(action in truth) if truth else None,raw_correct=int(raw in truth) if truth else None,
                    correct_mass=sum(distribution.get(a,0.) for a in truth) if truth else None,
                    exact_value=value,root_mse=(value-exact)**2 if exact is not None and value is not None else None,
                    raw_q_max=float(max(q[list(legal)])),raw_q_mse=(net_value-exact)**2 if exact is not None else None,
                    target_q={a:float(q[a]) for a in sorted(truth)},target_q_search={a:qsearch.get(a) for a in sorted(truth)},
                    target_visits={a:visits.get(a) for a in sorted(truth)},target_prior={a:prior.get(a) for a in sorted(truth)} if prior else {},
                    coverage=d.get("root_coverage"),max_depth=max(depths,default=0),first_correct=min(firsts,default=None),
                    simulations=d.get("simulations",0),reason=d.get("root_tactic"),fallback=bool(d.get("fallback")),
                    neural_evals=d.get("inference_calls",0 if d.get("exact_tactical_decision") else 1),seconds=seconds)

    raw_probs=dict(zip(legal,map(float,raw_distribution),strict=True))
    tactical_start=perf_counter()
    t=tactical(state)
    direct_seconds=perf_counter()-tactical_start
    rows=[]
    if search_mode=="screen":
        rows.append(row("raw",0,raw,raw_probs,{},raw_seconds))
        control=int(np.random.default_rng(SEED).choice(t.actions)) if t.reason else raw
        mask={a:1/len(t.actions) for a in t.actions} if t.reason else raw_probs
        rows.append(row("tactical",0,control,mask,dict(exact_value=t.value,exact_tactical_decision=bool(t.reason),
                        root_tactic=t.reason),direct_seconds if t.reason else raw_seconds+direct_seconds))
    snapshots={}
    tag=point if search_mode!="pv" else f"{point}/pv"
    decision=yield from tagged(puct_requests(state,np.random.default_rng(SEED),simulations=budgets[-1],
                                enhanced=True,collect_metrics=True,detailed=True,checkpoints=budgets[:-1],
                                observe=snapshots.__setitem__),tag)
    snapshots[budgets[-1]]=decision
    for n in budgets:
        d=snapshots.get(n,decision).diagnostics
        completed=d["simulations"]
        assert completed==n or d["exact_tactical_decision"]
        distribution={a:v/completed for a,v in d["visits"].items()} if completed else d["probabilities"]
        rows.append(row("pv" if search_mode=="pv" else "p0",n,snapshots.get(n,decision).action,
                        distribution,d,d["seconds"]))
    return rows


def fixed(models,point,cases,budgets,mode):
    point_models=dict(models)
    if mode=="pv":
        point_models[f"{point}/pv"]=DDQNInference(models[point].model,"DDQN-PV")
    states=[reconstruct(c["moves"]) for c in cases.values()]
    jobs=[]
    for i in range(0,len(states),20):
        batch=states[i:i+20]
        start=perf_counter()
        outputs,_=models[point].raw(batch)
        seconds=(perf_counter()-start)/len(batch)
        for (name,case),state,q in zip(list(cases.items())[i:i+20],batch,outputs,strict=True):
            jobs.append(fixed_worker(name,case,point,state,q,budgets,mode,seconds))
    return [r for rows in drive_requests(jobs,point_models) for r in rows]


def setup(work,train,points,az_sha):
    cfg=work/"setup.json"
    if cfg.exists():
        old=read(cfg)
        if old["checkpoints"]!=points or old["az_sha"]!=az_sha:
            raise ValueError("Frozen input changed while resuming")
        return old
    cases,audit=make(train)
    cfg_data=dict(checkpoints=points,az_sha=az_sha,audit=audit,cases=cases,starts=openings(cases),
                  seed=SEED,noise=False,temperature_sampling=False,guidance=False,c=1.5,radius=2,
                  main_simulations=512,classical_nodes=1000,classical_depth=16,discount_kappa=.25)
    write(cfg,cfg_data)
    return cfg_data


def native_probe(work,cfg,models):
    selected=read(work/"selection.json")
    rows=[]
    for point in dict.fromkeys(("initial",*selected["cohort"])):
        evaluator=models[point]
        warm=reconstruct(())
        evaluator.raw([warm])
        for mode in ("raw","tactical"):
            for name,opening in cfg["starts"].items():
                if not name.startswith("holdout"):
                    continue
                state=reconstruct(opening["moves"])
                rng=np.random.default_rng(opening["seed"])
                start=perf_counter()
                legal=state.legal_actions()
                t=tactical(state) if mode=="tactical" else None
                if t is not None and t.reason:
                    action=int(rng.choice(t.actions))
                    calls=0
                else:
                    q,_=evaluator.raw([state])
                    action=raw_pick(q[0],legal,rng)
                    calls=1
                rows.append(dict(checkpoint=point,mode=mode,opening=name,seed=opening["seed"],action=action,
                                 seconds=perf_counter()-start,neural_evals=calls))
    write_csv(work/"native_latency.csv",rows)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,default=Path("tmp/exp004_phase7/formal"))
    cli.add_argument("--az",type=Path,default=Path("tmp/exp004_phase5/enhanced_az/formal/transition_26256.model.pt"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--fixed-only",action="store_true")
    cli.add_argument("--native-only",action="store_true")
    args=cli.parse_args()
    work=args.output
    work.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    with lock(work/".evaluation.lock"),sqlite3.connect(work/"phase7b.sqlite3") as db:
        started=perf_counter()
        models,points,az_sha=frozen(args.run,args.az,device_for("cuda"))
        cfg=setup(work,args.run,points,az_sha)
        if args.native_only:
            native_probe(work,cfg,models)
            return
        db.execute("CREATE TABLE IF NOT EXISTS results(kind TEXT,key TEXT,row TEXT,PRIMARY KEY(kind,key))")
        cases=cfg["cases"]
        tasks=[(r["name"],(models,r["name"],cases,(512,),"screen")) for r in points if r["alias"]==r["name"]]
        groups=run_units(db,"fixed",tasks,fixed)
        write_csv(work/"fixed.csv",[r for group in groups for r in group])
        logging.info("Checkpoint fixed screening available after %.1f s",perf_counter()-started)
        if not args.fixed_only:
            from .matches import run
            run(work,db,cfg,models,[r for group in groups for r in group],started)


if __name__=="__main__":
    main()
