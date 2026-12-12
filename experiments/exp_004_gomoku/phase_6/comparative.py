"""Final frozen-policy paired evaluation using the Phase 5B game driver."""
import argparse
from functools import partial
import json
import logging
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np

from ..learning.checkpoints import load_model
from ..learning.neural import device_for
from ..phase_2.search import Config, POLICIES
from ..phase_3.enhanced.runtime import lock, verify
from ..phase_4a.pilot import write_csv
from ..phase_5.batched import BatchInference, drive, puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_5.enhanced.experiment import TEACHER, TEACHER_SHA
from ..phase_5.formal_eval import drive_requests, evaluate_matches
from ..phase_5.search_effectiveness.fixed import load_frozen
from ..phase_5.search_effectiveness.matches import worker
from .neural_ab import AB_P, AB_PV, TACTICAL_AB, decide as neural_ab


PHASE = Path(__file__).resolve().parents[1]
PHASE5B = PHASE/"phase_5/results/search_effectiveness"
PURE, ENHANCED, RAW = "pure:2400", "enhanced:2400", "raw:2400"
AB, C2, DDQN, PATTERN = "Alpha-Beta", "C2", "DDQN", "Pattern Heuristic"


def plan(neural=False):
    cases = json.loads((PHASE5B/"cases.json").read_text(encoding="utf-8"))["cases"]
    starts = {k: cases[k]["moves"] for k in ("quiet_03", "quiet_04")}
    seeds = dict(quiet_03=620321, quiet_04=620322)
    pairs = {
        "time/0.1": [(DDQN, RAW), (DDQN, PATTERN), (AB, DDQN), (C2, DDQN), (PURE, DDQN), (PURE, ENHANCED)],
        "time/1": [(AB, DDQN), (AB, ENHANCED), (C2, DDQN), (PURE, DDQN), (PURE, ENHANCED),
                   (ENHANCED, DDQN), (ENHANCED, RAW)],
        "time/5": [(AB, ENHANCED), (AB, DDQN), (ENHANCED, DDQN)],
        "sim/128": [(PURE, ENHANCED)],
        "sim/2048": [(PURE, ENHANCED)],
    }
    if neural:
        common=[(a,b) for a in (AB_P,AB_PV) for b in (AB,ENHANCED,DDQN)]
        pairs={"time/0.1":common,"time/1":common+[(AB_P,AB_PV)],"time/5":[(AB_P,ENHANCED),(AB_PV,AB)]}
    def use_second(lane,a,b):
        if neural:
            return lane=="time/1" and b==ENHANCED
        return lane!="time/5" or (a,b)==(AB,ENHANCED)

    groups = [[(lane,a,b,opening,seeds[opening],swap)
               for a,b in rivals for opening in starts if opening=="quiet_03" or use_second(lane,a,b)
               for swap in (False,True)] for lane,rivals in pairs.items()]
    return starts, seeds, groups


def fixed_probe(model, adapters, work):
    cases=json.loads((PHASE5B/"cases.json").read_text(encoding="utf-8"))["cases"]
    rows=[]
    for name,case in cases.items():
        if case["suite"]!="new" or not case["correct"]:
            continue
        state=reconstruct(case["moves"])
        for limit in (.1,1.):
            for policy in (AB,TACTICAL_AB,AB_P,AB_PV,ENHANCED):
                rng=np.random.default_rng(620401)
                started=perf_counter()
                if policy==ENHANCED:
                    inference_start=model.stats.forward+model.stats.transfer
                    d=drive(puct_requests(state,rng,simulations=100000,seconds=limit,
                                          enhanced=True,collect_metrics=True),model)
                    d.diagnostics["inference_seconds"]=model.stats.forward+model.stats.transfer-inference_start
                else:
                    search=POLICIES[AB] if policy==AB else None
                    cfg=Config(depth=16,seconds=limit,nodes=None)
                    d=search(state,state.legal_actions(),cfg,rng) if search else adapters[policy](state,cfg,rng)
                elapsed=perf_counter()-started
                info=d.diagnostics
                depths=info.get("tree_depth_distribution",{})
                expanded=info.get("expanded")
                rows.append(dict(case=name,goal=case["goal"],policy=policy,limit=limit,action=int(d.action),
                                 correct=d.action in case["correct"],seconds=elapsed,nodes=info.get("nodes"),
                                 depth=info.get("completed_depth",max(depths,default=0)),
                                 expanded=expanded,cutoffs=info.get("cutoffs"),
                                 cutoff_rate=info["cutoffs"]/expanded if expanded else None,
                                 neural_evals=info.get("inference_calls",0),neural_seconds=info.get("inference_seconds",0),
                                 simulations=info.get("simulations"),fallback=info.get("fallback",False)))
        logging.info("Fixed Neural AB comparison: %s",name)
        write_csv(work/"fixed.csv",rows)


def run(root, work, neural=False):
    device = device_for("cuda")
    models, manifests = load_frozen(root, device)
    teacher_record = verify(TEACHER.with_name(TEACHER.name.removesuffix(".model.pt")+".json"))
    if teacher_record["sha256"][TEACHER.name] != TEACHER_SHA:
        raise ValueError("Unexpected DDQN checkpoint")
    teacher, _ = load_model(TEACHER,"ddqn",device)
    starts, seeds, schedule = plan(neural)
    adapters={name:partial(neural_ab,name,inference=models["2400"]) for name in (TACTICAL_AB,AB_P,AB_PV)} if neural else {}
    config = dict(starts=starts,seeds=seeds,schedule=schedule,manifests={"2400":manifests["2400"],DDQN:teacher_record},
                  precision="native frozen CUDA",seconds=(.1,1,5),simulations=(128,2048),time_batch=1,
                  sim_batch=4,alpha_beta_depth=16,noise=False,temperature=False,guidance=False)
    if neural:
        config["neural_ab"]=True
    started = perf_counter()

    def runner(nets, specs, prefixes, *, on_result):
        jobs=[]
        for lane,a,b,opening,seed,swap in specs:
            mode,point = a.split(":") if ":" in a else ("native","2400")
            jobs.append(worker((lane,point,b,opening,seed,swap,mode),prefixes[opening],teacher,
                               subject_override=a,adapters=adapters))
        if specs[0][0].startswith("time/"):
            for i,job in enumerate(jobs):
                row, = drive_requests([job],nets,batch_limit=1)
                on_result(i,row)
        else:
            drive_requests(jobs,nets,batch_limit=4,on_result=on_result)

    with sqlite3.connect(work/"games.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        record = json.dumps(config,sort_keys=True)
        original = db.execute("SELECT value FROM config").fetchone()
        if original is None:
            db.execute("INSERT INTO config VALUES (?)",(record,))
            db.commit()
        elif original[0]!=record:
            raise ValueError("Comparative evaluation inputs changed")
        rows = evaluate_matches(db,models,starts,schedule,runner=runner,storage="comparative")
    games, decisions = [], []
    for i,row in enumerate(rows):
        actions = row.pop("decisions")
        games.append(dict(game=i,**row))
        decisions.extend(dict(game=i,lane=row["lane"],budget=row["budget"],**d) for d in actions)
    write_csv(work/"games.csv",games)
    write_csv(work/"decisions.csv",decisions)
    config["match_seconds"] = perf_counter()-started
    if neural:
        fixed_probe(models["2400"],adapters,work)
    config["elapsed_seconds"] = perf_counter()-started
    (work/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=Path("tmp/exp004_phase5"))
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--neural",action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    with lock(args.output/".comparative.lock"):
        run(args.root,args.output,args.neural)


if __name__ == "__main__":
    main()
