"""Batched frozen search-budget diagnostics with resumable output."""
import argparse
from hashlib import file_digest
import json
import logging
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ...learning.checkpoints import load_model
from ...learning.neural import AZ_CONTEXT, device_for
from ...phase_3.enhanced.runtime import lock, verify
from ...phase_4.candidates import radius_2
from ...phase_4a.pilot import run_units, write_csv
from ...phase_4c.variants import decide_variant
from ..batched import BatchInference, drive, puct_requests
from ..curriculum import reconstruct
from ..enhanced.experiment import MODE, RESULTS
from ..formal_eval import drive_requests, tagged
from ..profiling import entropy

BUDGETS=(64,128,256,512,1024,2048,4096)
ABLATION=(128,512,2048,4096)
MODELS=("pretrained","2400","4000")
SEED=527202
OPTIONS=dict(raw={},pure={},enhanced=dict(enhanced=True),uniform_prior=dict(enhanced=True,uniform_prior=True),
             policy_only=dict(enhanced=True,zero_value=True),uniform_zero=dict(enhanced=True,uniform_prior=True,zero_value=True))


def load_frozen(root, device):
    archived=json.loads((RESULTS/"enhanced/checkpoint_manifest.json").read_text(encoding="utf-8"))
    names={"pretrained":"pretrained","2400":"transition_26256","4000":"transition_46581"}
    models,config={},{}
    for checkpoint,stem in names.items():
        folder=root/"enhanced_az"/("expert" if checkpoint=="pretrained" else "formal")
        manifest=verify(folder/f"{stem}.json")
        meta=manifest["metadata"]
        expected=0 if checkpoint=="pretrained" else int(checkpoint)
        if (manifest != archived[stem] or meta["architecture"] != AZ_CONTEXT or meta["training_mode"] != MODE
                or meta["stats"]["games"] != expected):
            raise ValueError(f"Unexpected frozen model: {checkpoint}")
        path=folder/f"{stem}.model.pt"
        net,_=load_model(path,"az",device)
        if sum(t.numel() for t in net.parameters()) != 317378:
            raise ValueError("Model size differs")
        models[checkpoint]=BatchInference(net)
        config[checkpoint]=dict(file=path.name,**manifest)
    return models,config


def details(name, case, state, mode, budget, decision, raw_probs, raw_action, raw_value, raw_seconds, checkpoint):
    d={} if decision is None else decision.diagnostics
    selected=raw_action if decision is None else decision.action
    visits=d.get("visits",{})
    q=d.get("q_values",{})
    prior=d.get("probabilities",raw_probs) if mode!="C2" else {}
    correct=case["correct"]
    done=d.get("simulations",0)
    order=(sorted(visits,key=lambda a:(-visits[a],-(q.get(a) or 0.),a)) if visits else
           sorted(prior if prior else raw_probs,key=lambda a:(-(prior or raw_probs)[a],a)))
    first=d.get("first_visits",{})
    hits=[first[a] for a in correct if a in first]
    targets={a:dict(raw_prior=raw_probs[a],prior=prior.get(a),visits=visits.get(a),q=q.get(a),
                    prior_rank=1+sum(v>prior[a] for v in prior.values()) if a in prior else None,
                    search_rank=1+sum(n>visits[a] for n in visits.values()) if a in visits else None)
             for a in correct}
    depths=d.get("tree_depth_distribution",{})
    root_reason=d.get("root_tactic",d.get("root_reason"))
    seconds=raw_seconds if decision is None else d["seconds"]
    root_value=d.get("root_value")
    exact_leaves=d.get("internal_exact",d.get("exact_leaf_returns",0))
    if isinstance(exact_leaves,dict):
        exact_leaves=sum(exact_leaves.values())
    return dict(checkpoint=checkpoint,name=name,suite=case["suite"],family=case["family"],goal=case["goal"],
                horizon=case["horizon"],color=case["color"],mode=mode,budget=budget,action=selected,raw_action=raw_action,
                correct=int(selected in correct) if correct else None,raw_correct=int(raw_action in correct) if correct else None,
                differs=int(selected!=raw_action),targets=targets,first_correct_visit=min(hits) if hits else None,
                radius_excluded=sorted(set(correct)-set(radius_2(state))),visits=done,legal=len(raw_probs),
                candidates=d.get("candidate_count",len(visits) if visits else len(raw_probs)),root_reason=root_reason,
                fallback=d.get("fallback",False),exact_value=d.get("exact_value",d.get("root_exact_value")),
                coverage=sum(n>0 for n in visits.values())/len(visits) if done and visits else None,
                revisits=done-sum(n>0 for n in visits.values()) if visits else None,
                visit_entropy=entropy(np.array(list(visits.values()))/done) if done and visits else None,
                mean_depth=sum(int(k)*v for k,v in depths.items())/sum(depths.values()) if depths else None,
                max_depth=max(map(int,depths)) if depths else None,
                exact_leaves=exact_leaves,
                singletons=d.get("internal_singletons"),neural_evals=d.get("inference_calls",int(mode=="raw")),
                seconds=seconds,simulations_per_second=done/seconds if seconds else None,
                root_value=root_value,network_value=raw_value,pv=d.get("pv",[]),
                top3=[dict(action=a,prior=prior.get(a),visits=visits.get(a),q=q.get(a)) for a in order[:3]])


def worker(checkpoint,name,case,state,mode,budgets,prediction):
    legal=state.legal_actions()
    raw,value,duration=prediction
    raw_action=int(np.random.default_rng(SEED).choice(np.asarray(legal)[raw==raw.max()]))
    probabilities=dict(zip(legal,map(float,raw),strict=True))
    snapshots={}
    if mode=="C2":
        for budget in budgets:
            snapshots[budget]=decide_variant("C2",state,np.random.default_rng(SEED),simulations=budget)
    elif mode!="raw":
        result=yield from tagged(puct_requests(state,np.random.default_rng(SEED),simulations=max(budgets),
                                 checkpoints=budgets[:-1],observe=snapshots.__setitem__,collect_metrics=True,detailed=True,
                                 **OPTIONS[mode]),checkpoint)
        snapshots[budgets[-1]]=result
        if not result.diagnostics["simulations"]:
            snapshots=dict.fromkeys(budgets,result)
    else:
        snapshots[0]=None
    rows=[]
    preceding=None
    for budget in budgets:
        row=details(name,case,state,mode,budget,snapshots[budget],probabilities,raw_action,value,duration,checkpoint)
        top={r["action"] for r in row["top3"]}
        row["top3_jaccard_previous"]=len(top & preceding)/len(top | preceding) if preceding is not None else None
        preceding=top
        rows.append(row)
    return rows


def group(models,checkpoint,mode,budgets,cases):
    states=[reconstruct(case["moves"]) for case in cases.values()]
    started=perf_counter()
    results=models[checkpoint]([(s,s.legal_actions()) for s in states])
    amortized=(perf_counter()-started)/len(states)
    workers=[worker(checkpoint,name,case,state,mode,budgets,(*prediction,amortized))
             for (name,case),state,prediction in zip(cases.items(),states,results,strict=True)]
    return [row for rows in drive_requests(workers,models) for row in rows]


def units(models,checkpoints,modes,budgets,cases):
    pairs=list(cases.items())
    return [(f"{p}/{mode}/{i}",(models,p,mode,budgets if mode!="raw" else (0,),dict(pairs[i:i+20])))
            for p in checkpoints for mode in modes for i in range(0,len(cases),20)]


def run(root, output, casefile):
    models,manifests=load_frozen(root,device_for("cuda"))
    cases=json.loads(casefile.read_text(encoding="utf-8"))["cases"]
    subsets={}
    for name,case in cases.items():
        key=case["suite"],case["family"]
        subsets.setdefault(key,[])
        if len(subsets[key])<2:
            subsets[key].append(name)
    selected=[n for ns in subsets.values() for n in ns]
    subset={name:cases[name] for name in selected}
    # C2's terminal rollouts have a different cost model. Include one board per family.
    classical={ns[0]:cases[ns[0]] for ns in subsets.values()}
    with casefile.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    config=dict(models=manifests,case_sha256=digest,budgets=BUDGETS,ablation_budgets=ABLATION,seed=SEED,
                ablation_cases=selected,classical_cases=list(classical),noise=False,temperature=False,guidance=False,
                timing="Batched fixed-case latency. Raw inference amortized within each group.",
                torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0))
    with sqlite3.connect(output/"fixed.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        record=json.dumps(config,sort_keys=True)
        previous=db.execute("SELECT value FROM config").fetchone()
        if previous is None:
            db.execute("INSERT INTO config VALUES (?)",(record,))
            db.commit()
        elif previous[0]!=record:
            raise ValueError("Fixed evaluation inputs differ from saved data")
        (output/"fixed_config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
        jobs=units(models,MODELS,("raw","pure","enhanced"),BUDGETS,cases)
        raw=[r for block in run_units(db,"scaling",jobs,group) for r in block]
        write_csv(output/"scaling.csv",raw)
        ab=units(models,MODELS[1:],("uniform_prior","policy_only","uniform_zero"),ABLATION,subset)
        ab+=units(models,("4000",),("C2",),ABLATION,classical)
        rows=[r for block in run_units(db,"ablation",ab,group) for r in block]
        rows.extend(r for r in raw if r["checkpoint"] in MODELS[1:] and r["mode"]=="enhanced"
                    and r["budget"] in ABLATION and r["name"] in subset)
        write_csv(output/"ablation.csv",rows)


def single_board_probe(root, output, casefile):
    models,_=load_frozen(root,device_for("cuda"))
    checkpoint=json.loads((output/"match_config.json").read_text(encoding="utf-8"))["chosen"]
    cases=json.loads(casefile.read_text(encoding="utf-8"))["cases"]
    rows=[]
    for name in ("quiet_01","forced5_03"):
        state=reconstruct(cases[name]["moves"])
        model=models[checkpoint]
        model([(state,state.legal_actions())])
        for budget in (128,512,1024,4096):
            for mode in ("pure","enhanced"):
                started=perf_counter()
                decision=drive(puct_requests(state,np.random.default_rng(SEED),simulations=budget,
                                             collect_metrics=True,**OPTIONS[mode]),model)
                elapsed=perf_counter()-started
                d=decision.diagnostics
                rows.append(dict(checkpoint=checkpoint,case=name,mode=mode,budget=budget,simulations=d["simulations"],
                                 neural_evals=d["inference_calls"],seconds=elapsed,action=decision.action,
                                 depth=max(d["tree_depth_distribution"],default=0)))
    write_csv(output/"single_board_cost.csv",rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","output","cases"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--serial-probe",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),logging.FileHandler(args.output/"fixed.log",encoding="utf-8")])
    with lock(args.output/".fixed.lock"):
        if args.serial_probe:
            single_board_probe(args.root,args.output,args.cases)
        else:
            run(args.root,args.output,args.cases)


if __name__=="__main__":
    main()
