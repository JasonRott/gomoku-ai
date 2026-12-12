"""Screen and expand color-swapped fixed-budget and serial equal-time matches."""
import argparse
from collections import defaultdict
import csv
from functools import partial
import json
import logging
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ...core.board import Board
from ...learning.checkpoints import load_model
from ...learning.neural import device_for
from ...phase_2.search import Config, POLICIES
from ...phase_3.ddqn import policy as ddqn_policy
from ...phase_3.enhanced.runtime import lock, verify
from ...phase_4a.pilot import write_csv
from ...phase_4c.variants import decide_variant
from ..batched import puct_requests
from ..curriculum import reconstruct
from ..enhanced.experiment import TEACHER, TEACHER_SHA
from ..formal_audit import Trace
from ..formal_cases import OPENING_SEEDS, openings
from ..formal_eval import drive_requests, evaluate_matches, tagged
from .fixed import MODELS, OPTIONS, load_frozen

SIM=(128,512,2048,4096)
TIME=(.1,.5,1.,2.,5.)
NODES={128:256,512:512,2048:1024,4096:2048}
BASES=("Pattern Heuristic","DDQN","C2","Alpha-Beta")


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as source:
        return list(csv.DictReader(source))


def choose_fixed(work):
    rows=read_csv(work/"scaling.csv")
    def wins(checkpoint, mode, budgets):
        return sum(int(r["correct"]) for r in rows if r["checkpoint"]==checkpoint and r["mode"]==mode
                   and r["suite"]=="new" and r["correct"]!="" and int(r["budget"]) in budgets)
    checkpoints={p:wins(p,"enhanced",(512,2048,4096)) for p in MODELS}
    checkpoint=max(reversed(MODELS),key=checkpoints.get)
    ablation=read_csv(work/"ablation.csv")
    group=defaultdict(int)
    for r in ablation:
        if (r["checkpoint"] in ("2400","4000") and r["mode"] in ("policy_only","uniform_prior","uniform_zero")
                and r["suite"]=="new" and r["correct"]!="" and int(r["budget"]) in (512,2048)):
            group[r["checkpoint"],r["mode"]]+=int(r["correct"])
    alternative=max(group,key=group.get)
    return checkpoint, checkpoints, alternative, {"|".join(k):v for k,v in group.items()}


def make_specs(lane, budgets, model, mode, rivals, names, seeds):
    return [[(f"{lane}/{budget:g}",model,rival,name,seeds[name],swapped,mode)
             for rival in rivals for name in names for swapped in (False,True)] for budget in budgets]


def worker(spec, prefix, teacher, *, subject_override=None, adapters=None):
    branch, checkpoint, rival, opening, seed, swap, mode=spec
    lane,value=branch.split("/")
    seconds=float(value) if lane=="time" else None
    simulations=int(value) if lane=="sim" else 100000
    nodes=NODES[simulations] if lane=="sim" else None
    subject=subject_override or f"{mode}:{checkpoint}"
    black,white=(rival,subject) if swap else (subject,rival)
    board=Board.from_snapshot(reconstruct(prefix))
    trace=Trace()
    for a in prefix:
        trace.place(a)
    moves=list(prefix)
    decisions=[]
    wall=perf_counter()
    while board.winner is None:
        s=board.snapshot()
        side=board.player
        policy=black if side==1 else white
        rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(len(moves),int(side==-1))))
        started=perf_counter()
        d={}
        policy_mode,point=policy.split(":") if ":" in policy else (policy,None)
        ab=policy_mode=="Alpha-Beta" or adapters is not None and policy in adapters
        searching=ab or policy_mode=="C2" or point is not None and policy_mode!="raw"
        if point is not None:
            if policy_mode=="raw":
                legal=s.legal_actions()
                prior,_=yield point,(s,legal)
                action=int(rng.choice(np.asarray(legal)[prior==prior.max()]))
            else:
                decision=yield from tagged(puct_requests(s,rng,simulations=simulations,seconds=seconds,
                                                    collect_metrics=True,**OPTIONS[policy_mode]),point)
                action,d=decision.action,decision.diagnostics
        elif policy=="C2":
            decision=decide_variant("C2",s,rng,simulations=simulations,seconds=seconds)
            action,d=decision.action,decision.diagnostics
        elif policy=="Alpha-Beta":
            decision=POLICIES["Alpha-Beta"](s,s.legal_actions(),Config(depth=16,nodes=nodes,seconds=seconds),rng)
            action,d=decision.action,decision.diagnostics
        elif ab:
            decision=adapters[policy](s,Config(depth=16,nodes=nodes,seconds=seconds),rng)
            action,d=decision.action,decision.diagnostics
        elif policy=="DDQN":
            action=ddqn_policy(teacher,s,s.legal_actions(),rng).action
        else:
            action=POLICIES[policy](s,s.legal_actions(),Config(seconds=None),rng).action
        elapsed=perf_counter()-started
        kind,hit=trace.tactical(action)
        trace.place(action)
        depths=d.get("tree_depth_distribution",{})
        exact=bool(d.get("exact_tactical_decision"))
        completed=d.get("simulations",0)
        visited=d.get("nodes")
        if (exact and completed or lane=="sim" and searching and not exact and not ab
                and completed!=simulations or nodes is not None and visited is not None and visited>nodes):
            raise ValueError(f"Decision budget mismatch for {policy}")
        decisions.append(dict(ply=len(moves),side=side,policy=policy,action=action,seconds=elapsed,
                              limit=seconds if searching else None,
                              overrun=max(0.,elapsed-seconds) if searching and seconds else None,
                              simulations=completed,nodes=visited,completed_depth=d.get("completed_depth"),
                              max_depth=max(depths) if depths else None,
                              mean_depth=sum(k*v for k,v in depths.items())/sum(depths.values()) if depths else None,
                              search_budget=simulations if searching and not ab else None,
                              node_budget=nodes if ab else None,
                              exact=exact,reason=d.get("root_tactic",d.get("root_reason")),
                              fallback=bool(d.get("fallback")),opportunity=kind,hit=bool(hit),
                              expanded=d.get("expanded"), cutoffs=d.get("cutoffs"),
                              exact_leaves=d.get("exact_leaves"), inference_seconds=d.get("inference_seconds"),
                              neural_evals=d.get("inference_calls",int(policy_mode in ("DDQN","raw")))))
        board.make(action)
        moves.append(action)
    if trace.winner!=board.winner:
        raise ValueError("Independent terminal replay disagrees")
    return dict(lane=lane,budget=value,checkpoint=checkpoint,subject=subject,opponent=rival,opening=opening,
                seed=seed,black=black,white=white,initial_plies=len(prefix),winner=board.winner,
                subject_reward=board.winner*(-1 if swap else 1),game_seconds=perf_counter()-wall,
                moves=moves,decisions=decisions)


def drive_matches(models, specs, starts, *, teacher, serial, on_result):
    workers=[worker(spec,starts[spec[3]],teacher) for spec in specs]
    if not serial:
        return drive_requests(workers,models,on_result=on_result)
    result=[]
    for i,job in enumerate(workers):
        row,=drive_requests([job],models,batch_limit=1)
        on_result(i,row)
        result.append(row)
    return result


def run(root,work,casefile):
    device=device_for("cuda")
    models,manifests=load_frozen(root,device)
    teacher_record=verify(TEACHER.with_name(TEACHER.name.removesuffix(".model.pt")+".json"))
    if teacher_record["sha256"][TEACHER.name]!=TEACHER_SHA:
        raise ValueError("Unexpected Enhanced DDQN opponent")
    teacher,_=load_model(TEACHER,"ddqn",device)
    definitions=json.loads(casefile.read_text(encoding="utf-8"))["cases"]
    starts={name:list(moves) for name,moves in openings().items()}
    starts.update({f"fresh_{name}":case["moves"] for name,case in definitions.items() if case["family"]=="quiet" and case["suite"]=="new"})
    seeds=OPENING_SEEDS | {name:527300+i for i,name in enumerate(starts) if name not in OPENING_SEEDS}
    checkpoint, scores, variant, variant_scores=choose_fixed(work)
    opponents=(*BASES,f"raw:{checkpoint}")
    old_names=tuple(OPENING_SEEDS)
    sim_screen=make_specs("sim",SIM,checkpoint,"enhanced",opponents,old_names[:2],seeds)
    time_screen=make_specs("time",TIME,checkpoint,"enhanced",opponents,(old_names[1],),seeds)
    fixed=partial(drive_matches,teacher=teacher,serial=False)
    timed=partial(drive_matches,teacher=teacher,serial=True)
    config=dict(chosen=checkpoint,checkpoint_screen=scores,chosen_ablation=variant,ablation_screen=variant_scores,
                starts=starts,seeds=seeds,sim_budgets=SIM,seconds=TIME,alpha_beta_nodes=NODES,
                alpha_beta_depth=16,time_serial=True,noise=False,temperature=False,guidance=False,
                checkpoints=manifests,teacher_sha256=TEACHER_SHA)
    with sqlite3.connect(work/"matches.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        record=json.dumps(config,sort_keys=True)
        saved=db.execute("SELECT value FROM config").fetchone()
        if saved is None:
            db.execute("INSERT INTO config VALUES (?)",(record,))
            db.commit()
        elif record!=saved[0]:
            raise ValueError("Match inputs have changed")
        (work/"match_config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
        logging.info("Selected %s and ablation %s using %s / %s",checkpoint,variant,scores,variant_scores)
        screen=evaluate_matches(db,models,starts,sim_screen,runner=fixed,storage="sim_screen")
        # More openings for 128 and a higher affordable budget. All 4096 conditions remain in the screen.
        selected=max(SIM[1:3], key=lambda n:sum(r["subject_reward"] for r in screen
                        if int(r["budget"])==n and r["opponent"] in ("DDQN","Alpha-Beta",f"raw:{checkpoint}")))
        followup=make_specs("sim",(128,selected),checkpoint,"enhanced",
                           ("DDQN","Alpha-Beta",f"raw:{checkpoint}"),tuple(starts)[2:],seeds)
        followup+=make_specs("sim",(128,selected),checkpoint,"pure",
                            ("Pattern Heuristic",f"raw:{checkpoint}"),old_names[:2],seeds)
        ap,am=variant
        followup+=make_specs("sim",(selected,),ap,am,("DDQN",f"raw:{ap}"),old_names[:2],seeds)
        expansion=evaluate_matches(db,models,starts,followup,runner=fixed,storage="sim_followup")
        timing=evaluate_matches(db,models,starts,time_screen,runner=timed,storage="time_screen")
        # Expand the middle wall-clock condition across the other archived openings and two new ones.
        extra_names=(old_names[0],old_names[2],*tuple(starts)[3:5])
        time_followup=make_specs("time",(1.,),checkpoint,"enhanced",("DDQN","Alpha-Beta",f"raw:{checkpoint}"),
                                 extra_names,seeds)
        more=evaluate_matches(db,models,starts,time_followup,runner=timed,storage="time_followup")
        config.update(sim_screen=sim_screen,sim_followup=followup,time_screen=time_screen,time_followup=time_followup,
                      expanded_sim_budget=selected)
        (work/"match_config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
        games,decisions=[],[]
        for label, rows in (("sim_screen",screen),("sim_followup",expansion),("time_screen",timing),("time_followup",more)):
            for game in rows:
                row=dict(game)
                moves=row.pop("decisions")
                index=len(games)+1
                games.append(dict(game=index,stage=label,**row))
                decisions.extend(dict(game=index,lane=row["lane"],budget=row["budget"],**d) for d in moves)
        write_csv(work/"games.csv",games)
        write_csv(work/"decisions.csv",decisions)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","output","cases"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),logging.FileHandler(args.output/"matches.log",encoding="utf-8")])
    with lock(args.output/".matches.lock"):
        run(args.root,args.output,args.cases)


if __name__=="__main__":
    main()
