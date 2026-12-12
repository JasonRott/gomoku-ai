"""Paired development and freeze-before-results 3-second Phase 7D matches."""

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from dataclasses import asdict
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3
from statistics import mean, median
from sys import maxsize
from time import perf_counter

import numpy as np
import torch

from ..core.board import Board
from ..final_integration.rapfi import provenance
from ..final_integration.registry import Budget, REFERENCE, STRATEGIES, artifacts, decide, verified
from ..final_integration.tournament import audit, export
from ..phase_2.search import Config, alpha_beta
from ..phase_3.enhanced.runtime import lock
from ..phase_4a.pilot import run_units
from ..phase_5.curriculum import reconstruct
from ..phase_7b.experiment import read, write
from ..phase_7c.benchmark import choose_opening, external_stats
from .incremental import IncrementalPatterns
from .proofs import Proof, verify
from .rapfi_audit import ContinuousRapfi, RELEASE_DIR
from .validation import decide as hybrid

SECONDS = 3.
RAPFI = "rapfi"
MODELS = ("t31701","latest")
ORIGINAL_P0 = "t31701-p0"


def decoded(data):
    return Proof(data["value"],data["source"],tuple((a,decoded(child)) for a,child in data["children"]))


def strategy(key, state, rng, engine, moves, variant, backend):
    if key == RAPFI:
        return engine.choose(state,SECONDS,moves)
    if key.startswith("new-") or "/" in key:
        mode, model = key.split("/") if "/" in key else (variant,key.removeprefix("new-"))
        return hybrid(state,rng,model,"baseline" if mode=="S0" else backend,mode,
                      simulations=maxsize,seconds=SECONDS)
    if key == "ab-inc":
        return alpha_beta(state,state.legal_actions(),Config(seconds=SECONDS,nodes=None,depth=225),rng,
                          pattern_factory=IncrementalPatterns)
    return decide(key,state,Budget(seconds=SECONDS),rng,device="cuda",wall_only=True)


def play(black, white, seed, cohort, opening, variant, backend, release=RELEASE_DIR):
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    moves,decisions = [],[]
    board = Board()
    start = perf_counter()
    with ContinuousRapfi(release) if RAPFI in (black,white) else nullcontext() as engine:
        while board.winner is None:
            state = board.snapshot()
            ply = len(moves)
            side = int(board.player == -1)
            key = (black,white)[side]
            initial = perf_counter()
            chosen = strategy(key,state,streams[side],engine,moves,variant,backend)
            d = chosen.diagnostics
            proof = d.get("proof")
            if ply < 6 and key in opening and proof is None:
                lookup = key if key in STRATEGIES else "t31701-pv"
                action, selection, pool, probability = choose_opening(lookup,state,chosen,streams[side+2],6,2,ply)
            else:
                action, selection, pool, probability = chosen.action,"native",(),None
            elapsed = perf_counter()-initial
            deadline = SECONDS if key not in STRATEGIES or STRATEGIES[key].searches else None
            direct = bool(d.get("exact_tactical_decision"))
            depth = d.get("completed_depth",max(d.get("tree_depth_distribution",{}),default=0))
            nodes, selective, engine_ms, rounded = d.get("nodes"),None,None,False
            if key == RAPFI:
                depth,selective,nodes,engine_ms,rounded = external_stats(d["engine_diagnostics"])
            reason = (d.get("root_reason",d.get("root_tactic")) if direct else
                      d.get("proof_source","solved") if proof else "native" if deadline is None else
                      "deadline" if elapsed>=deadline else "engine_return")
            decisions.append(dict(ply=ply,side=board.player,policy=key,action=int(action),seconds=elapsed,
                                  deadline=deadline,overrun=max(elapsed-deadline,0.) if deadline else None,
                                  simulations=d.get("simulations"),nodes=nodes,depth=depth,
                                  direct=direct,fallback=bool(d.get("fallback")),stop=reason,
                                  budget=dict(seconds=SECONDS,simulations=None,nodes=None),native_action=int(chosen.action),
                                  selection=selection,sample_probability=probability,alternatives=list(pool),
                                  neural_evals=d.get("inference_calls",int("inference_seconds" in d)),
                                  vcf_seconds=d.get("vcf",{}).get("seconds",0),proven_nodes=d.get("proven_nodes",0),
                                  certificate=asdict(proof) if proof else None,
                                  opening_values={a:dict(prior=d.get("probabilities",{}).get(a),
                                                         visits=d.get("visits",{}).get(a),q=d.get("q_values",{}).get(a))
                                                  for a in set(pool)|{int(chosen.action)}} if ply<6 else {},
                                  engine_ms=engine_ms,selective_depth=selective,external_nodes_rounded=rounded,
                                  engine_diagnostics=d.get("engine_diagnostics")))
            board.make(int(action))
            moves.append(int(action))
    game = dict(cohort=cohort,black=black,white=white,seed=seed,opening="empty",initial_plies=0,moves=moves,
                winner=board.winner,trajectory=sha256(bytes(moves)).hexdigest(),seconds=perf_counter()-start,
                decisions=decisions)
    validate(game)
    return game


def validate(game):
    audit(game)
    moves = game["moves"]
    for decision in game["decisions"]:
        if decision["certificate"] is None:
            continue
        p = decoded(decision["certificate"])
        state = reconstruct(moves[:decision["ply"]])
        if not verify(state,p) or (p.value==1 and p.move != decision["action"]):
            raise ValueError("Tournament returned an invalid or unfollowed proof")


def paired(cohort, left, right, count, seed, explorers=()):
    for i in range(count):
        for a,b in ((left,right),(right,left)):
            yield dict(cohort=cohort,black=a,white=b,seed=seed+i,explorers=list(explorers))


def results(db, directory, stage, jobs, variant, backend):
    path = directory/f"{stage}_schedule.json"
    if path.exists() and read(path)!=jobs:
        raise ValueError(f"Cannot change frozen schedule {stage}")
    write(path,jobs)
    units = [(f'{j["cohort"]}/{j["seed"]}/{j["black"]}/{j["white"]}',
              (j["black"],j["white"],j["seed"],j["cohort"],j["explorers"],variant,backend)) for j in jobs]
    rows = run_units(db,stage,units,play)
    # Export separately from immutable per-game SQLite checkpoints.
    dest = directory/stage
    dest.mkdir(exist_ok=True)
    for row in rows:
        validate(row)
    export(dest,rows)
    return rows


def development():
    jobs = []
    for i,mode in enumerate(("S1","S2","S3")):
        for n,model in enumerate(MODELS):
            a,b = f"{mode}/{model}",f"S0/{model}"
            jobs.extend(paired("Development",a,b,1,740000+i*100+n*10,(a,b)))
    modes = ("DevNative","DevP0Only","DevPVOnly","DevBoth")
    a,b = "t31701-p0","t31701-pv"
    for i,(mode,opening) in enumerate(zip(modes,((),(a,),(b,),(a,b)),strict=True)):
        # The same seeds and seat assignments support descriptive factorial contrasts.
        jobs.extend(paired(mode,a,b,2,744000,opening))
    for i,model in enumerate(MODELS):
        a = f"S3/{model}"
        jobs.extend(paired("CostExternal",a,RAPFI,1,745000+i*100,(a,)))
    return jobs


def score(rows, policy):
    values = [r["winner"]*(1 if r["black"]==policy else -1)
              for r in rows if policy in (r["black"],r["white"])]
    return mean((1+v)/2 for v in values) if values else None


def selection(work,dev,backend):
    with (work/"tactical_runs.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    candidates = {}
    for variant in ("S0","S1","S2","S3"):
        arm = [r for r in rows if r["variant"]==variant and r["timed"]=="True"]
        quiet = median(float(r["seconds"]) for r in arm if r["goal"]=="unknown")
        match = [score([r for r in dev if r["cohort"]=="Development"],f"{variant}/{model}") for model in MODELS]
        candidates[variant] = dict(hits=sum(r["correct"]=="True" for r in arm),
                                   proofs=sum(r["proof_value"]=="1" for r in arm),quiet=quiet,paired_score=match)
    winner = "S1" if backend!="baseline" else "S0"
    baseline = candidates[winner]
    for mode in ("S2","S3"):
        arm = candidates[mode]
        if (arm["hits"] >= candidates[winner]["hits"] and arm["proofs"] > candidates[winner]["proofs"]
                and arm["quiet"] <= baseline["quiet"]+.025 and mean(arm["paired_score"]) >= .5):
            winner = mode
    arm = candidates[winner]
    dev_score = arm["paired_score"]
    model = "t31701"
    if dev_score[1] is not None and dev_score[0] is not None and dev_score[1]>dev_score[0]:
        model = "latest"
    return dict(variant=winner,checkpoint=model,backend=backend,diagnostics=candidates,
                selection_rule="prefer fastest equivalent backend; proofs need nondecreasing tactical hits, additional verified wins, quiet overhead <=25 ms, and development score >=0.5; choose model by that arm's development score, t31701 on ties",
                opening_rule="Phase 7C top-2 over six plies; sampled matches reported separately from Native")


def formal_schedule(selected,dev,inc):
    model = selected["checkpoint"]
    rival = next(m for m in MODELS if m!=model)
    main,other = f"new-{model}",f"new-{rival}"
    frozen = f"{model}-pv"
    ab = "ab-inc" if inc else "ab"
    secondary = ("initial-p0",REFERENCE,"latest-tactical",ab,"neural-ab-p")
    native_pairs = [(main,frozen),(main,other),(main,ORIGINAL_P0),(main,RAPFI),(main,REFERENCE),
                    (other,f"{rival}-pv"),(main,ab),(ab,"neural-ab-p"),(other,"initial-p0"),
                    (other,ORIGINAL_P0)]
    if selected["variant"]=="S0":
        native_pairs = [pair for pair in native_pairs if pair[1] not in (frozen,f"{rival}-pv")]
    core_sec = mean(r["seconds"] for r in dev if r["cohort"]=="Development")
    external_sec = mean(r["seconds"] for r in dev if r["cohort"]=="CostExternal")
    # Reserve the two 40-game targets. Reduce only secondary allocations to fit.
    cap = 5*3600
    # Apply a floor for expensive search matches. The 7C 100-game mean was 105 seconds.
    core_estimate = max(105.,core_sec)
    external_estimate = max(105.,external_sec)
    p0_blocks = 10
    ext_blocks = 10
    if 134*core_estimate+28*external_estimate > cap:
        secondary = (REFERENCE,ab)
    if 128*core_estimate+28*external_estimate > cap:
        p0_blocks = 8
        ext_blocks = 8
    jobs = []
    for i,(a,b) in enumerate(native_pairs):
        jobs.extend(paired("Native",a,b,2 if a==main and b in (frozen,RAPFI) else 1,750000+100*i))
    central = ((main,frozen,20),(main,other,20),(main,ORIGINAL_P0,p0_blocks))
    if selected["variant"]=="S0":
        central = ((main,other,20),(main,ORIGINAL_P0,20),(main,"initial-p0",10))
        secondary = tuple(key for key in secondary if key!="initial-p0")
    for i,(a,b,n) in enumerate(central):
        jobs.extend(paired("Stochastic",a,b,n,756000+100*i,(a,b)))
    jobs.extend(paired("External",main,RAPFI,ext_blocks,764000,(main,)))
    for i,b in enumerate(secondary):
        jobs.extend(paired("Stochastic",main,b,1,760000+100*i,(main,b)))
    jobs.extend(paired("Stochastic",other,ORIGINAL_P0,1,763000,(other,ORIGINAL_P0)))
    jobs.extend(paired("External",REFERENCE,RAPFI,2,765000,(REFERENCE,)))
    counts = Counter(row["cohort"] for row in jobs)
    external_games = counts["External"]+4  # includes two Native Rapfi colour pairs
    est = (len(jobs)-external_games)*core_estimate + external_games*external_estimate
    return dict(jobs=jobs,core_dev_mean_seconds=core_sec,external_dev_mean_seconds=external_sec,
                estimated_seconds=est,planned_games=len(jobs),counts=counts,
                stop="Frozen finite schedule; finish a game before saving; restart unfinished game on resume")


def manifest(selected):
    chosen = ("ddqn-enhanced","latest","t31701","az-2400")
    model_info = {key:dict(sha256=artifacts()[key][1],architecture=artifacts()[key][3],
                           source=artifacts()[key][4]) for key in chosen}
    for model in chosen:
        verified(model)
    return dict(**selected,weights=model_info,rapfi=provenance(RELEASE_DIR),seconds=SECONDS,batch=1,opening=[],proof_nodes=800,
                vcf_depth=9,vcf_time_fraction=.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--stage",choices=("development","formal","all"),default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    work = args.output
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),logging.FileHandler(work/"tournament_progress.log",encoding="utf-8")])
    backend = read(work/"backend_selection.json")["selected"]["backend"]
    classical = read(work/"classical_selection.json")["incremental"]
    if read(work/"rapfi.json")["release"] != provenance(RELEASE_DIR):
        raise ValueError("Rapfi engine differs from the protocol-audited release")
    with lock(work/"owner.lock"),sqlite3.connect(work/"phase7d.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT,key TEXT,row TEXT,PRIMARY KEY(kind,key))")
        dev = results(db,work,"development",development(),"S1",backend)
        if args.stage=="development":
            return
        chosen = selection(work,dev,backend)
        config = manifest(chosen)
        plan = formal_schedule(chosen,dev,classical)
        frozen = work/"formal_config.json"
        if frozen.exists() and read(frozen)!={"config":config,"plan":plan}:
            raise ValueError("Cannot change Phase 7D configuration once formal results exist")
        write(frozen,dict(config=config,plan=plan))
        official = results(db,work,"formal",plan["jobs"],chosen["variant"],backend)
        write(work/"complete.json",dict(games=len(official),seconds=sum(r["seconds"] for r in official)))


if __name__ == "__main__":
    main()
