"""Resumable, paired empty-board tournament using the frozen Phase 7 strategies."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ..core.board import Board
from ..final_integration.rapfi import Rapfi, provenance, smoke
from ..final_integration.registry import Budget, DEPTH_LIMIT, REFERENCE, ROOT, STRATEGIES, decide
from ..final_integration.tournament import REPRESENTATIVES, audit, export
from ..phase_3.enhanced.runtime import lock
from ..phase_4.candidates import CANDIDATE_GENERATORS
from ..phase_4a.pilot import run_units
from ..phase_5.curriculum import reconstruct
from ..phase_7b.experiment import read, tactical, write

SECONDS = 3.
RAPFI = "rapfi"
CORES = ("t31701-p0", "latest-p0", "t31701-pv", "latest-pv", "latest-tactical")
PILOT_PAIRS = (("latest-p0", "t31701-p0"), ("t31701-pv", "latest-tactical"),
               ("ab", REFERENCE), (RAPFI, "latest-p0"))
# Adjacent comparisons deliberately include the lower-strength policies.
SCREEN_CHAIN = ("random", "uct", "ddqn-original", "az-original-pure", "tactical", "c2", "pattern",
                "ab", "neural-ab-p", "az-2400-enhanced", REFERENCE, "latest-raw", "latest-tactical",
                "t31701-tactical", "initial-p0", "t31701-p0", "latest-p0", "latest-pv", "t31701-pv")
RAPFI_RIVALS = ("latest-tactical", "t31701-p0", "latest-p0")
CORE_BASE = (("t31701-p0", "latest-p0"), ("t31701-p0", "t31701-pv"), ("latest-p0", "latest-pv"),
             ("t31701-pv", "latest-pv"), ("latest-p0", "latest-tactical"))
assert set(SCREEN_CHAIN) == set(REPRESENTATIVES) | {"latest-raw", "t31701-tactical", "t31701-pv", "latest-pv"}


def choose_opening(policy, state, original, rng, plies, k, ply, *, explain=False):
    d = original.diagnostics
    if ply >= plies:
        return original.action, "native", (), None
    guard = tactical(state)
    if guard.reason or d.get("exact_tactical_decision"):
        return original.action, "tactic_guard", (), None
    visits, q = d.get("visits"), d.get("q_values")
    mode = None
    if visits and max(visits.values(), default=0) > 0:
        peak = max(visits.values())
        scores = {int(a):float(v) for a,v in visits.items() if v >= .5*peak and v > 0}
        mode = "root_visits"
    elif STRATEGIES[policy].method in ("ddqn", "ddqn-tactical") and q:
        peak = max(q.values())
        scores = {int(a):float(v) for a,v in q.items() if v >= peak-.2}
        mode = "legal_q"
    elif policy == "random":
        candidates = CANDIDATE_GENERATORS["radius_2"](Board.from_snapshot(state))
        # The Random arm retains random behavior inside a geometrically local legal set.
        return int(rng.choice(candidates)), "local_random", tuple(map(int,candidates)), None
    else:
        # Root candidates without individual scores do not justify stochastic substitution.
        return original.action, "no_scored_alternatives", (), None
    ranked = sorted(scores, key=lambda a:(-scores[a], a != original.action, a))[:k]
    if len(ranked) < 2:
        return original.action, mode, tuple(ranked), None
    values = np.asarray([scores[a] for a in ranked])
    weights = values if mode == "root_visits" else np.exp((values-values.max())/.1)
    weights /= weights.sum()
    action = int(rng.choice(ranked,p=weights))
    return action, mode, tuple(ranked), float(weights[ranked.index(action)])


def external_stats(lines):
    pattern = re.compile(r"Depth (\d+)-(\d+) \| Eval .*?\| Node ([\d.]+)([KMG]?) \| Time (\d+)ms")
    for line in reversed(lines):
        match = pattern.search(line)
        if match:
            depth, selective, nodes, suffix, ms = match.groups()
            return int(depth), int(selective), round(float(nodes)*{"":1,"K":1000,"M":10**6,"G":10**9}[suffix]), int(ms), bool(suffix)
    return None, None, None, None, False


def choose(policy, state, rng, device, engine=None, fixed=None):
    if policy == RAPFI:
        return engine.choose(state,SECONDS)
    options = Budget(seconds=SECONDS) if fixed is None else fixed
    return decide(policy,state,options,rng,device=device,wall_only=fixed is None)


def play(black,white,seed,cohort,device,rapfi_dir,plies=0,k=2,prefix_only=False):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    moves, decisions = [], []
    board = Board()
    budget = dict(seconds=SECONDS,simulations=None,nodes=None)
    start = perf_counter()
    with Rapfi(rapfi_dir) if RAPFI in (black,white) else nullcontext() as engine:
        while board.winner is None and (not prefix_only or len(moves) < 6):
            ply, side = len(moves), int(board.player == -1)
            player = (black,white)[side]
            state = board.snapshot()
            begin = perf_counter()
            picked = choose(player,state,streams[side],device,engine)
            if plies and player != RAPFI:
                action, selection, candidates, probability = choose_opening(
                    player,state,picked,streams[side+2],plies,k,ply)
            else:
                action, selection, candidates, probability = picked.action,"native",(),None
            elapsed = perf_counter()-begin
            d = picked.diagnostics
            direct = bool(d.get("exact_tactical_decision"))
            limit = SECONDS if player == RAPFI or STRATEGIES[player].searches else None
            depth = d.get("completed_depth",max(d.get("tree_depth_distribution",{}),default=0))
            nodes = d.get("nodes")
            selective = engine_ms = None
            rounded = False
            if player == RAPFI:
                depth,selective,nodes,engine_ms,rounded = external_stats(d["engine_diagnostics"])
            if direct:
                stop = d.get("root_reason") or d.get("root_tactic")
            elif limit is None:
                stop = "native"
            elif elapsed >= limit:
                stop = "deadline"
            elif depth == DEPTH_LIMIT:
                stop = "structural_depth"
            else:
                stop = "engine_return" if player != RAPFI else "external_return"
            decisions.append(dict(ply=ply,side=board.player,policy=player,action=int(action),seconds=elapsed,
                                  deadline=limit,overrun=max(elapsed-limit,0.) if limit else None,
                                  simulations=d.get("simulations"),nodes=nodes,depth=depth,direct=direct,
                                  stop=stop,fallback=bool(d.get("fallback")),budget=budget,
                                  neural_evals=d.get("inference_calls",int("inference_seconds" in d and nodes is None)),
                                  neural_seconds=d.get("inference_seconds"),native_action=int(picked.action),
                                  selection=selection,alternatives=list(candidates),sample_probability=probability,
                                  engine_ms=engine_ms,external_selective_depth=selective,external_nodes_rounded=rounded,
                                  engine_diagnostics=d.get("engine_diagnostics")))
            board.make(int(action))
            moves.append(int(action))
    result = dict(black=black,white=white,winner=board.winner,moves=moves,initial_plies=0,opening="empty",
                  seed=seed,family="Empty",trajectory=sha256(bytes(moves)).hexdigest(),cohort=cohort,
                  seconds=perf_counter()-start,decisions=decisions)
    if not prefix_only:
        audit(result)
    return result


def blocks(pairs, repeats, seed):
    for i,(left,right) in enumerate(pairs):
        for j in range(repeats):
            for a,b in ((left,right),(right,left)):
                yield a,b,seed+100*i+j


def load_run(db,work,kind,plan,cohort,device,rapfi_dir,plies=0,k=2,prefix_only=False):
    path = work/f"{kind}_schedule.json"
    manifest = dict(jobs=[list(v) for v in plan],cohort=cohort,plies=plies,k=k,prefix_only=prefix_only)
    if path.exists() and read(path) != manifest:
        raise ValueError(f"{kind} schedule changed")
    write(path,manifest)
    jobs = [(f"{seed}/{a}/{b}",(a,b,seed,cohort,device,rapfi_dir,plies,k,prefix_only)) for a,b,seed in plan]
    return run_units(db,kind,jobs,play)


def opening_pilot(db,work,device,rapfi_dir):
    pairs = (("t31701-p0","latest-pv"),("latest-tactical","latest-p0"))
    plan = list(blocks(pairs,2,713_000))
    summaries = []
    for k in (1,2,3):
        rows = load_run(db,work,f"opening{k}",plan,f"opening{k}",device,rapfi_dir,6,k,True)
        changed = [d for r in rows for d in r["decisions"] if d["action"]!=d["native_action"]]
        assert not any(d["direct"] or d["selection"]=="tactic_guard" for d in changed)
        distinct = len({r["trajectory"] for r in rows})
        summaries.append(dict(k=k,prefixes=len(rows),distinct=distinct,changed=len(changed),
                              pilot_seconds=sum(r["seconds"] for r in rows),sequences=[r["moves"] for r in rows]))
    # Use k=2 unless top-3 produces more observed variability with relatively few alterations.
    two,three = summaries[1:]
    selected = 3 if three["distinct"]>two["distinct"] and three["changed"]<=12 else 2
    write(work/"opening_choice.json",dict(k=selected,plies=6,pilot=summaries))
    return selected


def verify_setup(work,device,rapfi_dir):
    # Reuse checkpoint verification and warming. Supply the empty opening without
    # invoking Final Integration's unrelated nonempty opening generator.
    from ..final_integration.registry import _load, artifacts, verified
    models = {}
    for key in SCREEN_CHAIN:
        artifact = STRATEGIES[key].artifact
        if not artifact or artifact in models:
            continue
        path, digest, kind, arch, source = artifacts()[artifact]
        _load(*verified(artifact),device)
        models[artifact] = dict(path=path.relative_to(ROOT).as_posix(),sha256=digest,kind=kind,
                                architecture=arch,source=source)
    meta = dict(models=models,rapfi=provenance(rapfi_dir),device=device,
                gpu=torch.cuda.get_device_name(0) if device=="cuda" else None,torch=str(torch.__version__),
                seconds=SECONDS,batch=1,starting_moves=[],depth=DEPTH_LIMIT,simulation_cap=None,
                native_random_methods=["random","uct","c2"],core=CORES,
                core_target=100,native_seed_repeats=2,stochastic_max_seed_repeats=10,
                stopping="fixed seed blocks, adjusted once using pilot cost",rapfi_stochastic=False)
    path = work/"config.json"
    if path.exists() and read(path) != json.loads(json.dumps(meta)):
        raise ValueError("Frozen run provenance changed")
    write(path,meta)
    if not (work/"rapfi_smoke.json").exists():
        write(work/"rapfi_smoke.json",smoke(rapfi_dir))
    for key in SCREEN_CHAIN:
        choose(key,reconstruct([]),np.random.default_rng(0),device,
               fixed=Budget(seconds=.02,simulations=1,nodes=3,depth=2))


def main():
    process_start = perf_counter()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rapfi",type=Path,default=ROOT/"tmp/exp004_integration/rapfi_250615")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--stage",choices=("pilot","all"),default="all")
    args=parser.parse_args()
    work=args.output
    work.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    with lock(work/"owner.lock"),sqlite3.connect(work/"phase7c.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT,key TEXT,row TEXT,PRIMARY KEY(kind,key))")
        verify_setup(work,args.device,args.rapfi)
        args_run=(args.device,args.rapfi)
        pilot=load_run(db,work,"cost",list(blocks(PILOT_PAIRS,1,712_000)),"pilot",*args_run)
        export(work,pilot,pilot=True)
        if args.stage=="pilot":
            return
        k=opening_pilot(db,work,*args_run)
        # Plan by measured wall cost before viewing any formal results. The pilot
        # pair median is supplemented with a conservative timed-search estimate.
        sample=sorted(r["seconds"] for r in pilot
                      if r["black"] in CORES+(RAPFI,) and r["white"] in CORES+(RAPFI,))
        estimated=float(np.median(sample))
        repeats=min(10,max(4,int(9000/(10*max(estimated,1.)))))
        write(work/"allocation.json",dict(pilot_core_median_seconds=estimated,core_repetitions=repeats,
                                          stochastic_core_games=10*repeats))
        screen_pairs=list(zip(SCREEN_CHAIN,SCREEN_CHAIN[1:]))
        native_pairs=list(dict.fromkeys([*screen_pairs,*CORE_BASE,(REFERENCE,RAPFI),
                                        *((RAPFI,s) for s in RAPFI_RIVALS),
                                        (RAPFI,"t31701-pv"),(RAPFI,"latest-pv")]))
        native_plan=[*blocks(native_pairs,1,714_000),*blocks(
            [*CORE_BASE,*((RAPFI,s) for s in (*RAPFI_RIVALS,"t31701-pv","latest-pv"))],1,718_000)]
        native=load_run(db,work,"native",native_plan,"Native",*args_run)
        export(work,native)
        stochastic_screen=load_run(db,work,"stochastic_screen",list(blocks(screen_pairs,1,721_000)),
                                   "Stochastic",*args_run,6,k)
        stochastic_core=load_run(db,work,"stochastic_core",list(blocks(CORE_BASE,repeats,725_000)),
                                 "Stochastic",*args_run,6,k)
        all_rows=native+stochastic_screen+stochastic_core
        export(work,all_rows)
        write(work/"complete.json",dict(games=len(all_rows),game_seconds=sum(r["seconds"] for r in all_rows),
                                        pilot_seconds=sum(r["seconds"] for r in pilot),
                                        final_invocation_seconds=perf_counter()-process_start))


if __name__=="__main__":
    main()
