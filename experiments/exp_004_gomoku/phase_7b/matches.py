"""Batched fixed-budget and serial latency comparison with preserved trajectories."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import logging
from time import perf_counter

import numpy as np

from ..core.board import Board
from ..phase_2.search import Config, POLICIES
from ..phase_4a.pilot import run_units, write_csv
from ..phase_4c.variants import decide_variant
from ..phase_5.batched import SearchSession, puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_5.formal_audit import Trace
from ..phase_5.formal_eval import drive_requests, evaluate_matches, tagged
from ..phase_7.play import raw_group
from ..phase_7a.games import prefix_probe
from .experiment import BUDGETS, fixed, raw_pick, read, tactical, write


AZ,AB,C2,PATTERN="az","alphabeta","c2","pattern"
BASE="p0:initial"


def specs(subject,opponent,openers,cap=512,seconds=None,mode="R0"):
    return [(subject,opponent,n,cap,seconds,mode,swap) for n in openers for swap in (False,True)]


def game(spec,opening,models):
    subject,opponent,name,cap,limit,mode,swap=spec
    sides=(opponent,subject) if swap else (subject,opponent)
    seed=opening["seed"]
    moves=list(opening["moves"])
    board=Board.from_snapshot(reconstruct(moves))
    token=object()
    cache=SearchSession(board.snapshot(),token,evaluator=models[subject.split(":")[1]],discount=True) if mode=="R2" else None
    decisions=[]
    begun=perf_counter()
    while board.winner is None:
        side=board.player
        actor=sides[side==-1]
        kind,_,point=actor.partition(":")
        rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(len(moves),int(side==-1))))
        start=perf_counter()
        s=board.snapshot()
        legal=s.legal_actions()
        d={}
        limit_here=limit if kind in ("p0",AZ,AB,C2) else None
        if kind in ("raw","tactical"):
            t=tactical(s) if kind=="tactical" else None
            if t is not None and t.reason:
                action=int(rng.choice(t.actions))
                d=dict(root_tactic=t.reason,exact_tactical_decision=True)
            else:
                q=yield f"raw/{point}",(s,legal)
                action=raw_pick(q,legal,rng)
                d=dict(inference_calls=1)
        elif kind in ("p0",AZ):
            session=cache if actor==subject else None
            evaluator=models[point] if session else None
            pick=yield from tagged(puct_requests(s,rng,simulations=cap if limit is None else 100000,
                                      seconds=limit,enhanced=True,collect_metrics=True,telemetry=True,session=session,
                                      binding=token,session_evaluator=evaluator,reuse_budget=512 if limit else cap),
                                   point if kind=="p0" else AZ)
            action,d=pick.action,pick.diagnostics
        elif kind==C2:
            pick=decide_variant("C2",s,rng,simulations=cap if limit is None else 100000,seconds=limit)
            action,d=pick.action,pick.diagnostics
        else:
            selected="Alpha-Beta" if kind==AB else "Pattern Heuristic"
            pick=POLICIES[selected](s,legal,Config(depth=16,nodes=1000 if kind==AB and limit is None else None,
                                                   seconds=limit_here),rng)
            action,d=pick.action,pick.diagnostics
        actual=perf_counter()-start
        board.make(action)
        mark=perf_counter()
        if cache is not None:
            cache.advance(action,board.snapshot())
        maintenance=(perf_counter()-mark if cache is not None else 0.)+d.get("discount_seconds",0.)
        elapsed=actual+(maintenance-d.get("discount_seconds",0.) if actor==subject else 0.)
        depths=d.get("tree_depth_distribution",{})
        completed=d.get("simulations",0)
        inherited=d.get("effective_inherited",0.)
        direct=bool(d.get("exact_tactical_decision"))
        decisions.append(dict(ply=len(moves),side=side,policy=actor,action=int(action),seconds=elapsed,
            limit=limit_here,overrun=max(0.,elapsed-limit_here) if limit_here is not None else None,
            simulations=completed,nodes=d.get("nodes"),depth=d.get("completed_depth",max(depths,default=0)),
            neural_evals=d.get("inference_calls",0),direct=direct,reason=d.get("root_tactic",d.get("root_reason")),
            fallback=bool(d.get("fallback")),hit=bool(d.get("reuse_hit")),old=d.get("inherited_visits",0.),
            effective_old=inherited,old_fraction=d.get("inherited_fraction",0.),
            fresh=sum(d.get("fresh_visits",{}).values()) if cache is not None and actor==subject else completed,
            tree_nodes=d.get("tree_nodes",0),tree_array_bytes=d.get("tree_array_bytes",0),
            cache_hits=d.get("cache_hits",0),maintenance_seconds=maintenance,
            fresh_action=d.get("fresh_action"),history_conflict=bool(d.get("history_conflict"))))
        moves.append(int(action))
    return dict(subject=subject,opponent=opponent,opening=name,family=opening["family"],seed=seed,cap=cap,
                limit=limit,mode=mode,swap=swap,black=sides[0],white=sides[1],winner=board.winner,
                score=board.winner*(-1 if swap else 1),initial_plies=len(opening["moves"]),moves=moves,
                trajectory=sha256(bytes(moves)).hexdigest(),seconds=perf_counter()-begun,decisions=decisions)


def runner(models,specifications,starts,*,on_result):
    sources=dict(models)
    sources.update({f"raw/{n}":raw_group(model) for n,model in models.items() if n!=AZ})
    jobs=[game(s,starts[s[2]],models) for s in specifications]
    if specifications[0][4] is None:
        drive_requests(jobs,sources,batch_limit=20,on_result=on_result)
    else:
        for i,job in enumerate(jobs):
            row,=drive_requests([job],sources,batch_limit=1)
            on_result(i,row)


def audit(cfg,g):
    initial=cfg["starts"][g["opening"]]
    assert initial["moves"]==g["moves"][:g["initial_plies"]] and initial["seed"]==g["seed"]
    trace=Trace()
    for a in initial["moves"]:
        trace.place(a)
    for a,d in zip(g["moves"][g["initial_plies"]:],g["decisions"],strict=True):
        actor=g["black" if trace.side==1 else "white"]
        assert trace.side==d["side"] and trace.ply==d["ply"] and actor==d["policy"] and a==d["action"]
        kind,_,_=actor.partition(":")
        if d["direct"]:
            status,hit=trace.tactical(a)
            assert status in ("win","block","multiple") and hit and not d["fallback"] and d["simulations"]==0
        elif g["limit"] is None and kind in ("p0",AZ,C2):
            assert d["simulations"]==g["cap"]
        if actor==AB and g["limit"] is None:
            assert d["nodes"]<=1000
        if d["limit"] is not None:
            assert d["limit"]==g["limit"] and d["overrun"]==max(0.,d["seconds"]-d["limit"])
        if actor==g["subject"] and g["mode"]=="R2":
            assert d["fresh"]==d["simulations"]
            old=d["effective_old"]
            assert old<=d["old"]+1e-7 and old<=.25*(g["cap"] if g["limit"] is None else 512)+1e-7
            if not d["direct"] and g["limit"] is None:
                assert d["old_fraction"]<=.20+1e-7
        trace.place(a)
    assert trace.winner==g["winner"] and g["score"]==g["winner"]*(-1 if g["swap"] else 1)
    assert g["trajectory"]==sha256(bytes(g["moves"])).hexdigest()


def process(work,db,cfg,models,storage,schedule):
    setup=work/f"{storage}_plan.json"
    encoded=[list(map(list,group)) for group in schedule]
    if setup.exists() and read(setup)!=encoded:
        raise ValueError(f"Resuming with different {storage} schedule")
    write(setup,encoded)
    rows=evaluate_matches(db,models,cfg["starts"],schedule,runner=runner,storage=storage)
    intended=[tuple(spec) for group in schedule for spec in group]
    actual=[(r["subject"],r["opponent"],r["opening"],r["cap"],r["limit"],r["mode"],r["swap"]) for r in rows]
    assert actual==intended
    for r in rows:
        audit(cfg,r)
    return rows


def save(work,stage,result):
    games,decisions=[],[]
    for i,g in enumerate(result,1):
        games.append(dict(game=i,cohort=stage,**{k:v for k,v in g.items() if k!="decisions"}))
        decisions.extend(dict(game=i,cohort=stage,**row) for row in g["decisions"])
    write_csv(work/f"{stage}_games.csv",games)
    write_csv(work/f"{stage}_decisions.csv",decisions)


def choose(points,screen,rows):
    peers=[p for p in points if p["name"]!="initial" and p["name"]==p["alias"]]
    if not peers:
        peers=points[:1]
    def rank(point,mode):
        policy=f'{mode}:{point["name"]}'
        games=[g for g in screen if g["subject"]==policy]
        actual=[r for r in rows if r["checkpoint"]==point["name"] and r["mode"]==mode and r["correct"] is not None]
        return (sum(g["score"] for g in games),sum(r["correct"] for r in actual if r["suite"]=="new"),
                sum(r["correct"] for r in actual),point["transitions"])
    ranked={mode:sorted(peers,key=lambda p:rank(p,mode),reverse=True) for mode in ("raw","p0")}
    raw,search=(ranked[m][0]["name"] for m in ("raw","p0"))
    latest=next(p["alias"] for p in points if p["name"]=="latest")
    cohort=list(dict.fromkeys((raw,search,latest)))
    by_mode={m:[dict(checkpoint=p["name"],rank=rank(p,m)) for p in ps] for m,ps in ranked.items()}
    return dict(raw=raw,planning=search,latest_alias=latest,cohort=cohort,rankings=by_mode)


def strata(starts,n):
    groups=defaultdict(list)
    for name,d in starts.items():
        if name.startswith("holdout"):
            groups[d["family"]].append(name)
    return [group[i] for i in range(max(map(len,groups.values()))) for group in groups.values() if i<len(group)][:n]


def run(work,db,cfg,models,fixed_rows,started):
    for name,model in models.items():
        s=reconstruct([])
        model([(s,s.legal_actions())])
    checkpoints=cfg["checkpoints"]
    unique=[p["name"] for p in checkpoints if p["name"]==p["alias"]]
    screen_names=[n for n in cfg["starts"] if n.startswith("screen")]
    screen_plan=[specs(f"{policy}:{p}",f"{policy}:initial",screen_names) for p in unique for policy in ("raw","p0")]
    screen=process(work,db,cfg,models,"screen",screen_plan)
    save(work,"screen",screen)
    selection=choose(checkpoints,screen,fixed_rows)
    write(work/"selection.json",selection)
    raw,plan=selection["raw"],selection["planning"]
    p0=f"p0:{plan}"
    logging.info("Shortlisted low-latency %s, planning %s, cohort %s",raw,plan,selection["cohort"])
    holdout=strata(cfg["starts"],20)
    primary=[(f"raw:{raw}","raw:initial"),(f"tactical:{raw}","tactical:initial"),
             (p0,f"tactical:{plan}"),(p0,BASE),(p0,AZ)]
    primary_plan=[specs(a,b,holdout) for a,b in primary]
    secondary=[specs(p0,b,holdout[:8]) for b in (AB,PATTERN,C2)]
    for left,right in combinations(selection["cohort"],2):
        secondary.extend(specs(f"{m}:{left}",f"{m}:{right}",holdout[:4]) for m in ("raw","p0"))
    # Confirmation of the low-latency and planning nominees against the same reference.
    add_raw={v for v in selection["cohort"] if v!=raw}
    add_plan={v for v in selection["cohort"] if v!=plan}
    secondary.extend(specs(f"raw:{v}","raw:initial",holdout) for v in sorted(add_raw))
    secondary.extend(specs(f"p0:{v}",BASE,holdout[:8]) for v in sorted(add_plan))
    main=process(work,db,cfg,models,"holdout",primary_plan+secondary)
    save(work,"holdout",main)
    # Keep the planning nominee fixed to avoid selecting on the Holdout itself.
    cases=cfg["cases"]
    pv_cases={n:c for n,c in cases.items() if c["suite"]=="new" and
              (c["proof_value"] is not None or c["goal"]=="necessary_defense")}
    scales=run_units(db,"scaling",[("p0",(models,plan,cases,BUDGETS,"scale")),
                                   ("pv",(models,plan,pv_cases,(512,1024),"pv"))],fixed)
    write_csv(work/"scaling.csv",[r for group in scales for r in group])
    representative=holdout[1:3]
    extra_plan=[specs(p0,b,representative,2048) for b in (BASE,AZ,AB)]
    extra_plan.extend(specs(p0,b,holdout[1:2],512,seconds=t) for t in (.1,1.,5.) for b in ("raw:initial",AZ,AB))
    extra_plan.append(specs(p0,BASE,holdout[:6],mode="R2"))
    extra_plan.extend((specs(p0,AZ,holdout[2:3],seconds=1.),specs(p0,AZ,representative,seconds=1.,mode="R2")))
    extra=process(work,db,cfg,models,"budget",extra_plan)
    save(work,"budget",extra)
    rows,forced=prefix_probe(models,plan,cfg["starts"][holdout[1]]["moves"])
    write_csv(work/"reuse_prefix.csv",rows)
    write(work/"forced_probe.json",forced)
    write(work/"run_time.json",dict(seconds=perf_counter()-started))
