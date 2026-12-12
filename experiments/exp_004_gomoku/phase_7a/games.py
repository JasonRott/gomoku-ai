"""Paired matches and frozen self-play using the shared PUCT batch scheduler."""
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
import logging
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
import torch

from ..core.board import Board
from ..phase_3.ddqn import policy as ddqn_policy
from ..phase_4a.pilot import run_units, write_csv
from ..phase_5.batched import InferenceStats, SearchSession, puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_5.formal_audit import Trace
from ..phase_5.formal_cases import openings
from ..phase_5.formal_eval import drive_requests, evaluate_matches, tagged
from .pilot import RAW, SEED, dump


def decision(state, rng, budget, seconds, session=None, token=None, telemetry=False, evaluator=None):
    return puct_requests(state,rng,simulations=budget,seconds=seconds,enhanced=True,collect_metrics=True,
                         session=session,binding=token,reuse_budget=1024 if seconds is not None else budget,
                         telemetry=telemetry,session_evaluator=evaluator)


def diagnostic(d):
    info=d.diagnostics
    depths=info.get("tree_depth_distribution",{})
    return dict(action=int(d.action),simulations=info.get("simulations",0),neural_evals=info.get("inference_calls",1),
                direct=bool(info.get("exact_tactical_decision")),reason=info.get("root_tactic"),
                fallback=bool(info.get("fallback")),depth=max(depths,default=0),
                hit=bool(info.get("reuse_hit")),inherited=info.get("inherited_visits",0.),
                effective_inherited=info.get("effective_inherited",0.),historical_fraction=info.get("inherited_fraction",0.),
                rho=info.get("rho",1.),cache_hits=info.get("cache_hits",0),nodes=info.get("tree_nodes",0),
                edges=info.get("tree_edges",0),fresh_action=info.get("fresh_action"),
                tree_array_bytes=info.get("tree_array_bytes",0),discount_seconds=info.get("discount_seconds",0.),
                history_conflict=bool(info.get("history_conflict")),effective=info.get("visits",{}),
                fresh=info.get("fresh_visits",info.get("visits",{})),history=info.get("inherited_distribution",{}))


def game(spec, prefix, ddqn, evaluator, *, tree_metrics=False):
    lane,budget,mode,variant,rival,opening,seed,swapped=spec
    limit=float(budget) if lane=="time" else None
    cap=int(budget) if limit is None else 100000
    sides=(rival,variant) if swapped else (variant,rival)
    board=Board.from_snapshot(reconstruct(prefix))
    trace=Trace()
    for a in prefix:
        trace.place(a)
    token=object()
    session=SearchSession(board.snapshot(),token,evaluator=evaluator,discount=mode=="R2") if mode!="R0" else None
    playing=list(prefix)
    rows=[]
    started=perf_counter()
    while board.winner is None:
        side=board.player
        policy=sides[int(side==-1)]
        rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(len(playing),int(side==-1))))
        state=board.snapshot()
        start=perf_counter()
        if policy==RAW:
            d=ddqn_policy(ddqn,state,state.legal_actions(),rng)
        else:
            cache=session if policy==variant else None
            d=yield from tagged(decision(state,rng,cap,limit,cache,token,tree_metrics,evaluator),policy)
        board.make(d.action)
        advance_seconds=0.
        if session is not None:
            mark=perf_counter()
            session.advance(d.action,board.snapshot())
            advance_seconds=perf_counter()-mark
        elapsed=perf_counter()-start
        trace.place(d.action)
        detail=diagnostic(d)
        simulations=detail["simulations"]
        if detail["direct"]:
            assert simulations==0 and detail["inherited"]==0
        if limit is None and policy!=RAW and not detail["direct"]:
            assert simulations==cap
            if mode=="R2" and policy==variant:
                assert detail["historical_fraction"]<=.2+1e-10
        rows.append(dict(ply=len(playing),side=side,policy=policy,seconds=elapsed,advance_seconds=advance_seconds,
                         overrun=max(0.,elapsed-limit) if limit is not None and policy!=RAW else 0.,**detail))
        playing.append(int(d.action))
    assert trace.winner==board.winner
    return dict(lane=lane,budget=budget,mode=mode,subject=variant,opponent=rival,opening=opening,seed=seed,
                swapped=swapped,black=sides[0],white=sides[1],initial_plies=len(prefix),moves=playing,
                winner=board.winner,subject_reward=board.winner*(-1 if swapped else 1),
                seconds=perf_counter()-started,decisions=rows)


def dispatch(nets, specs, starts, *, ddqn, on_result, batch_size=20, tree_metrics=False):
    jobs=[game(g,starts[g[5]],ddqn,nets[g[3]],tree_metrics=tree_metrics) for g in specs]
    if specs[0][0]=="time" or batch_size==1:
        for i,job in enumerate(jobs):
            row,=drive_requests([job],nets,batch_limit=1)
            on_result(i,row)
    else:
        drive_requests(jobs,nets,batch_limit=batch_size,on_result=on_result)


def prefix_probe(models, variant, prefix):
    """Exercise actual re-root, a divergent move and a unique-block pre-search."""
    # Follow one observed line and evaluate all policies on every recorded prefix.
    rows=[]
    trace=Trace()
    for a in prefix:
        trace.place(a)
    board=Board.from_snapshot(reconstruct(prefix))
    path=list(prefix)
    evaluator=models[variant]
    sessions={m:SearchSession(board.snapshot(),object(),evaluator=evaluator,discount=m=="R2") for m in ("R1","R2")}
    from ..phase_5.batched import drive
    for i in range(8):
        if board.winner is not None:
            break
        snapshot=board.snapshot()
        outcomes={}
        for mode in ("R0","R1","R2"):
            cache=sessions.get(mode)
            tracemalloc.start()
            started=perf_counter()
            d=drive(decision(snapshot,np.random.default_rng(SEED+i),128,None,cache,
                             cache.binding if cache else None,True,evaluator),evaluator)
            wall=perf_counter()-started
            _,peak=tracemalloc.get_traced_memory()
            tracemalloc.stop()
            outcomes[mode]=d
            record=diagnostic(d)
            if mode=="R2":
                assert record["historical_fraction"]<=.2+1e-10
            rows.append(dict(mode=mode,ply=len(path),prefix=path.copy(),peak_new_python_bytes=peak,**record,
                             profiled_seconds=wall))
        chosen=outcomes["R1"].action
        trace.place(chosen)
        board.make(chosen)
        path.append(int(chosen))
        for cache in sessions.values():
            cache.advance(chosen,board.snapshot())
    moves=[30,0,31,1,32,2,45,3]
    board=Board.from_snapshot(reconstruct(moves))
    token=object()
    cache=SearchSession(board.snapshot(),token,evaluator=evaluator)
    rng=np.random.default_rng(SEED)
    start=perf_counter()
    forced=drive(decision(board.snapshot(),rng,128,None,cache,token,evaluator=evaluator),evaluator)
    assert forced.action==4 and forced.diagnostics["root_tactic"]=="unique_defense" and forced.diagnostics["simulations"]==0
    board.make(forced.action)
    cache.advance(forced.action,board.snapshot())
    root=board.snapshot()
    projected=drive(decision(root,rng,128,None,cache,token,evaluator=evaluator),evaluator)
    assert projected.diagnostics["simulations"]==128
    reply=projected.action
    missing=next(a for a in root.legal_actions() if projected.diagnostics["visits"].get(a,0)==0)
    other=SearchSession(root,token,evaluator=evaluator)
    other.root=cache.root
    board.make(reply)
    cache.advance(reply,board.snapshot())
    hit=cache.root is not None
    board.unmake()
    board.make(missing)
    other.advance(missing,board.snapshot())
    assert hit and other.root is None
    return rows,dict(prefix=moves,forced_action=forced.action,forced_simulations=0,opponent_node_simulations=128,
                     projected_reply=reply,hit=hit,unexplored_reply=missing,unexplored_hit=False,
                     charged_seconds=perf_counter()-start,neural_evals=projected.diagnostics["inference_calls"])


def pair(lane,budget,mode,variants,opponents,names,seeds):
    return [(lane,budget,mode,v,o,n,seeds[n],swap) for v in variants for o in opponents
            for n in names for swap in (False,True)]


def stage(db,models,starts,ddqn,schedule,label,*,tree_metrics=False):
    started=perf_counter()
    rows=evaluate_matches(db,models,starts,schedule,storage=label,
                          runner=partial(dispatch,ddqn=ddqn,tree_metrics=tree_metrics))
    return rows,perf_counter()-started


def throughput_cell(models,ddqn,variant,mode,budget,batch,starts,seeds):
    model=models[variant]
    model.stats=InferenceStats()
    torch.cuda.reset_peak_memory_stats()
    allocated=torch.cuda.memory_allocated()
    jobs=[("selfplay",budget,mode,variant,variant,n,seeds[n],False) for n in list(starts)[:20 if batch==20 else 4]]
    rows=[]
    start=perf_counter()
    dispatch(models,jobs,starts,ddqn=ddqn,on_result=lambda i,r:rows.append(r),batch_size=batch,tree_metrics=True)
    seconds=perf_counter()-start
    stats=model.stats
    all_decisions=[d for g in rows for d in g["decisions"]]
    searched=[d for d in all_decisions if not d["direct"]]
    positions=len(all_decisions)
    simulations=sum(d["simulations"] for d in all_decisions)
    hist=asdict(stats)["histogram"]
    return dict(games=rows,summary=dict(mode=mode,budget=budget,batch=batch,games=len(rows),positions=positions,
                simulations=simulations,neural_evals=stats.evaluations,seconds=seconds,
                games_hour=3600*len(rows)/seconds,positions_s=positions/seconds,simulations_s=simulations/seconds,
                evaluations_s=stats.evaluations/seconds,effective_batch=stats.evaluations/max(stats.calls,1),
                cpu_seconds=max(0.,seconds-stats.forward-stats.transfer),encode_seconds=stats.encode,
                gpu_seconds=stats.forward,transfer_seconds=stats.transfer,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                peak_gpu_increment=torch.cuda.max_memory_allocated()-allocated,
                direct=len(all_decisions)-len(searched),search_positions=len(searched),
                peak_tree_nodes=max(d["nodes"] for d in all_decisions),peak_tree_edges=max(d["edges"] for d in all_decisions),
                peak_tree_array_bytes=max(d["tree_array_bytes"] for d in all_decisions),
                reuse_maintenance_seconds=sum(d["advance_seconds"]+d["discount_seconds"] for d in all_decisions),
                reuse_hits=sum(d["hit"] for d in all_decisions),cache_hits=sum(d["cache_hits"] for d in all_decisions),
                histogram=hist))


def export(work, game_rows, stem):
    games,decisions=[],[]
    for i,(stage_name,r) in enumerate(game_rows,1):
        data=dict(r)
        plies=data.pop("decisions")
        trace=Trace()
        for a in data["moves"][:data["initial_plies"]]:
            trace.place(a)
        assert len(data["moves"])-data["initial_plies"]==len(plies)
        for a,d in zip(data["moves"][data["initial_plies"]:],plies,strict=True):
            assert trace.side==d["side"] and trace.ply==d["ply"] and a==d["action"]
            trace.place(a)
            decisions.append(dict(game=i,stage=stage_name,lane=data["lane"],budget=data["budget"],mode=data["mode"],**d))
        assert trace.winner==data["winner"]
        games.append(dict(game=i,stage=stage_name,trajectory=sha256(bytes(data["moves"])).hexdigest(),**data))
    write_csv(work/f"{stem}.csv",games)
    write_csv(work/f"{stem}_decisions.csv",decisions)


def run(work,db,models,ddqn,fixed):
    started=perf_counter()
    picked=fixed["shortlist"]
    starts={k:list(v) for k,v in openings().items() if k in ("quiet_core","distributed")}
    names=tuple(starts)
    seeds={n:SEED+i for i,n in enumerate(names)}
    for evaluator in models.values():
        s=reconstruct(starts[names[0]])
        evaluator([(s,s.legal_actions())])
    stage1=[pair("sim",b,"R0",picked,(RAW,"AZ-PV"),names,seeds) for b in (128,1024)]
    # Enough openings for the fixed-budget comparison. Use the common distributed opener for deadline screening.
    stage1 += [pair("time",b,"R0",picked,(RAW,"AZ-PV"),("distributed",),seeds) for b in (.1,1.)]
    games,match_time=stage(db,models,starts,ddqn,stage1,"strength",tree_metrics=True)
    def merit(v):
        selected=[g for g in games if g["subject"]==v]
        return sum(g["subject_reward"] for g in selected if g["opponent"]==RAW),sum(g["subject_reward"] for g in selected)
    variant=max(picked,key=merit)
    rows,forced=prefix_probe(models,variant,starts["quiet_core"])
    write_csv(work/"reuse_prefix.csv",rows)
    dump(work/"forced_probe.json",forced)
    reuse=[pair("sim",b,m,(variant,),(RAW,),names,seeds) for m in ("R1","R2") for b in (128,1024)]
    reuse += [pair("time",1.,m,(variant,),(RAW,),("distributed",),seeds) for m in ("R1","R2")]
    after,reuse_time=stage(db,models,starts,ddqn,reuse,"reuse",tree_metrics=True)
    reference=[g for g in games if g["subject"]==variant and g["opponent"]==RAW and
               (g["lane"]=="sim" or g["budget"]==1.)]
    export(work,[("strength",g) for g in games]+[("reuse",g) for g in after],"games")
    reuse_results=reference+after
    def reuse_merit(m):
        selected=[g for g in reuse_results if g["mode"]==m and g["lane"]=="sim"]
        decisions=[d for g in selected for d in g["decisions"] if d["policy"]==variant and not d["direct"]]
        return sum(g["subject_reward"] for g in selected),-median(d["neural_evals"] for d in decisions)
    best_reuse=max(("R2","R1"),key=reuse_merit)
    extra={}
    rng=np.random.default_rng(SEED+100)
    for i in range(20):
        if i<2:
            extra[f"probe_{i:02}"]=starts[names[i]]
        else:
            pool=np.arange(225) if i%2 else np.array([r*15+c for r in range(4,11) for c in range(4,11)])
            extra[f"probe_{i:02}"]=[int(x) for x in rng.choice(pool,6,replace=False)]
    extra_seeds={n:SEED+105+i for i,n in enumerate(extra)}
    cells=[(f"{m}/{b}/{batch}",(models,ddqn,variant,m,b,batch,extra,extra_seeds))
           for b in (1024,512) for m in ("R0",best_reuse) for batch in (20,1)]
    probes=run_units(db,"throughput",cells,throughput_cell)
    write_csv(work/"throughput.csv",[r["summary"] for r in probes])
    export(work,[(f'{r["summary"]["mode"]}_{r["summary"]["budget"]}_batch{r["summary"]["batch"]}',g)
                 for r in probes for g in r["games"]],"selfplay")
    dump(work/"match_config.json",dict(variant=variant,reuse=best_reuse,starts=starts,seeds=seeds,strength=stage1,reuse_schedule=reuse,
         throughput_starts=extra,throughput_seeds=extra_seeds,match_seconds=match_time,reuse_seconds=reuse_time,
         total_seconds=perf_counter()-started,nominal_timed_discount_budget=1024,
         shortlist_scores={v:merit(v) for v in picked},reuse_scores={m:reuse_merit(m) for m in ("R0","R1","R2")}))


def supplement(work,db,models,ddqn):
    path=work/"match_config.json"
    config=json.loads(path.read_text(encoding="utf-8"))
    chosen=config["variant"]
    starts,seeds=config["starts"],config["seeds"]
    concentrated=("quiet_core",)
    # The distributed deadline screen had too few non-direct turns to exercise re-root.
    schedule=[pair("time",1.,mode,(chosen,),(RAW,),concentrated,seeds) for mode in ("R0","R1","R2")]
    schedule.append(pair("sim",2048,"R0",(chosen,),(RAW,"AZ-PV"),concentrated,seeds))
    for model in models.values():
        state=reconstruct(starts[concentrated[0]])
        model([(state,state.legal_actions())])
    rows,seconds=stage(db,models,starts,ddqn,schedule,"supplement",tree_metrics=True)
    export(work,[("supplement",r) for r in rows],"supplement")
    config.update(supplement=schedule,supplement_seconds=seconds)
    dump(path,config)
