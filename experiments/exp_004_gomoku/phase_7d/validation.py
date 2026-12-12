"""Fixed and timed Phase 7D comparisons without changing the frozen baselines."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
from sys import maxsize
from time import perf_counter
import tracemalloc

import numpy as np
import torch

from .backend import evaluator
from .incremental import IncrementalPatterns
from .proofs import Solved, vcf, verify
from ..core.board import Board
from ..core.policy import Decision
from ..final_integration.registry import PHASE
from ..phase_2.search import Config, alpha_beta
from ..phase_4a.pilot import write_csv
from ..phase_4.mcts import Cancelled
from ..phase_5.batched import drive, puct_requests
from ..phase_5.curriculum import canonical, reconstruct
from ..phase_7b.experiment import read, tactical, write

MODELS = ("t31701", "latest")
BACKENDS = ("baseline", "cuda-sync", "cuda-buffer", "cuda-graph", "cpu-buffer")
BUDGETS = (128, 512, 2048)


@cache
def inference(model, backend, pv):
    return evaluator(model, backend, pv=pv)


def decide(state, rng, model, backend, variant, *, simulations=512, seconds=None, recorder=None, audit_proofs=False,
           cancelled=None, detailed=False, stream=None, stream_interval=.5, stop_on_proof=False,
           session=None, reuse_budget=None):
    if cancelled is not None and cancelled.is_set():
        raise Cancelled
    if state.winner is not None:
        raise ValueError("Cannot search a terminal position.")
    if session is not None:
        key = (model,backend,variant)
        if session.evaluation_key not in (None,key):
            raise ValueError("Search session model, backend or variant changed")
        session.evaluation_key = key
    start = perf_counter()
    proof = None
    vcf_stats = {}
    if variant == "S3" and not tactical(state).reason:
        proof, vcf_stats = vcf(state, seconds=.3 if seconds is None else min(.3,seconds*.1), cancelled=cancelled)
    if cancelled is not None and cancelled.is_set():
        raise Cancelled
    if proof is not None:
        return Decision(proof.move, dict(proof=proof, vcf=vcf_stats, visits={}, q_values={}, probabilities={},
                                         tree_depth_distribution={}, simulations=0, fallback=False,
                                         inference_calls=0, proof_source="vcf", candidates=()))
    infer = recorder
    root_neural = None

    def evaluate(requests):
        # The search clock includes the first forward pass, including any cold capture.
        nonlocal infer, root_neural
        if infer is None:
            infer = inference(model, backend, variant != "P0")
        if stream is not None and recorder is None and root_neural is None:
            from ..phase_7a.evaluator import ddqn_outputs
            root, candidates = requests[0]
            legal = root.legal_actions()
            raw, _ = infer.raw([root])
            p, value = ddqn_outputs(raw[0],candidates,legal,.2)
            root_neural = dict(native_q_values={a:float(raw[0,a]) for a in legal},native_value=value)
            return [(p,0. if variant=="P0" else value)]
        return infer(requests)

    def emit(decision):
        if root_neural is not None:
            decision.diagnostics.update(root_neural)
        stream(decision)
    clock = max(1e-6,seconds-(perf_counter()-start)) if seconds is not None else None
    solver = Solved(state,capture=audit_proofs) if variant in ("S2","S3") else None
    result = drive(puct_requests(state,rng,enhanced=True,collect_metrics=True,
                                 simulations=simulations,seconds=clock,cancelled=cancelled,detailed=detailed,
                                 solved=solver,stream=emit if stream is not None else None,stream_interval=stream_interval,
                                 stop_on_proof=stop_on_proof,session=session,reuse_budget=reuse_budget,
                                 binding=session.binding if session is not None else None,
                                 session_evaluator=session.evaluator if session is not None else None),evaluate)
    if cancelled is not None and cancelled.is_set():
        raise Cancelled
    result.diagnostics.update(vcf=vcf_stats)
    if audit_proofs and solver is not None:
        result.diagnostics["witnesses"] = tuple(solver.witnesses.values())
    return result


def natural_positions():
    source = PHASE/"phase_7c/results/games.csv"
    with source.open(encoding="utf-8",newline="") as f:
        games = [{**r,"moves":json.loads(r["moves"])} for r in csv.DictReader(f)]
    chosen = [r for r in games if r["game"] in ("111","122","129","174")]
    yield "empty", []
    for r in chosen:
        for stage,ply in (("early",5),("middle",18)):
            if len(r["moves"]) > ply:
                prefix = r["moves"][:ply]
                if not tactical(reconstruct(prefix)).reason:
                    yield f'{stage}_{r["game"]}',prefix
    source = read(PHASE/"phase_7c/results/profile_positions.json")
    yield "natural_tactical",source["natural_tactical"]["moves"]


class Requests:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.digest = sha256()

    def __call__(self, requests):
        for s,legal in requests:
            self.digest.update(bytes(p+1 for p in s.cells))
            self.digest.update(bytes((s.player+1,len(legal),*legal)))
        return self.evaluator(requests)


def metrics(state,model,backend,variant,budget,seed,*,audit_proofs=False):
    limit = budget if isinstance(budget,float) else None
    start = perf_counter()
    decision = decide(state,np.random.default_rng(seed),model,backend,variant,
                      simulations=maxsize if limit else budget,seconds=limit,audit_proofs=audit_proofs)
    wall = perf_counter()-start
    d = decision.diagnostics
    return decision,dict(seconds=wall,simulations=d["simulations"],inference_calls=d["inference_calls"],
                         depth=max(d["tree_depth_distribution"],default=0),fallback=d["fallback"],
                         overrun=max(0.,wall-limit) if limit else None)


def divergence(left,right):
    def distribution(data):
        count = sum(data.values())
        return {a:n/count for a,n in data.items()} if count else {}
    a,b = map(distribution,(left,right))
    return .5*sum(abs(a.get(k,0)-b.get(k,0)) for k in a.keys() | b.keys())


def backend_stage(output):
    positions = dict(natural_positions())
    write(output/"positions.json",positions)
    measurements, equivalence, failures = [], [], {}
    for backend in BACKENDS:
        print(f"Backend {backend}",flush=True)
        try:
            for model in MODELS:
                infer = inference(model,backend,True)
                ref = inference(model,"baseline",True)
                state = reconstruct(positions["empty"])
                for _ in range(32):
                    infer([(state,state.legal_actions())])
                for name,moves in positions.items():
                    state = reconstruct(moves)
                    legal = state.legal_actions()
                    candidates = tactical(state).actions
                    if not candidates:
                        candidates = legal
                    raw_ref = ref.raw([state])[0][0,list(legal)]
                    raw_actual = infer.raw([state])[0][0,list(legal)]
                    pqref,vref = ref([(state,candidates)])[0]
                    pq,v = infer([(state,candidates)])[0]
                    traced_ref,traced_new = Requests(ref),Requests(infer)
                    params = dict(simulations=512,enhanced=True)
                    a = drive(puct_requests(state,np.random.default_rng(371),**params),traced_ref)
                    b = drive(puct_requests(state,np.random.default_rng(371),**params),traced_new)
                    equivalence.append(dict(model=model,backend=backend,position=name,
                                            q_max=float(np.max(np.abs(raw_ref-raw_actual))),
                                            prior_max=float(np.max(np.abs(pqref-pq))),value_abs=abs(vref-v),
                                            legal_prior=bool(np.all(pq>=0) and abs(pq.sum()-1)<1e-12),
                                            same_move=a.action==b.action,trace_match=traced_ref.digest.digest()==traced_new.digest.digest(),
                                            visits_tv=divergence(a.diagnostics["visits"],b.diagnostics["visits"])))
                    for variant in ("S1","P0"):
                        budgets = BUDGETS if variant == "S1" else (512,)
                        if variant == "S1" and name in ("empty","middle_122","early_111","natural_tactical"):
                            budgets = (*budgets,3.)
                        for budget in budgets:
                            for sample in range(2 if isinstance(budget,float) else 3):
                                if infer.device.type == "cuda":
                                    torch.cuda.reset_peak_memory_stats()
                                    base = torch.cuda.memory_allocated()
                                _, row = metrics(state,model,backend,variant,budget,718+sample)
                                peak = torch.cuda.max_memory_allocated()-base if infer.device.type == "cuda" else None
                                measurements.append(dict(model=model,backend=backend,position=name,variant=variant,
                                                         budget=budget,timed=isinstance(budget,float),sample=sample,
                                                         allocated_peak=peak,**row))
        except (RuntimeError,ValueError) as exc:
            if backend != "cuda-graph":
                raise
            failures[backend] = str(exc)[:600]
        write_csv(output/"backend_equivalence.csv",equivalence)
        write_csv(output/"backend_runs.csv",measurements)
    summaries = []
    for backend in BACKENDS:
        rows = [r for r in equivalence if r["backend"]==backend]
        comparable = [r for r in measurements if r["backend"]==backend and r["variant"]=="S1" and r["inference_calls"]>0]
        fixed = [r for r in comparable if not r["timed"]]
        timed = [r for r in comparable if r["timed"]]
        eligible = bool(rows) and backend not in failures and len(rows)==len(positions)*len(MODELS) and all(
            r["q_max"]<2e-5 and r["prior_max"]<2e-5 and r["value_abs"]<2e-5 and r["legal_prior"] and
            r["same_move"] and r["visits_tv"]<.05 for r in rows)
        seconds = [r["seconds"] for r in fixed if r["budget"]==512]
        summaries.append(dict(backend=backend, eligible=eligible, q_max=max((r["q_max"] for r in rows),default=None),
                              visit_tv_max=max((r["visits_tv"] for r in rows),default=None),
                              trace_matches=sum(r["trace_match"] for r in rows),checked=len(rows),
                              fixed512_median=median(seconds) if seconds else None,
                              fixed512_p95=float(np.quantile(seconds,.95)) if seconds else None,
                              evaluations_per_second=median(r["inference_calls"]/r["seconds"] for r in fixed) if fixed else None,
                              timed_simulations_per_second=median(r["simulations"]/r["seconds"] for r in timed) if timed else None))
    baseline = next(r for r in summaries if r["backend"]=="baseline")
    for row in summaries:
        row["speedup"] = baseline["fixed512_median"]/row["fixed512_median"] if row["fixed512_median"] else None
    write_csv(output/"backend_summary.csv",summaries)
    best = min((r for r in summaries if r["eligible"]),key=lambda r:r["fixed512_median"])
    write(output/"backend_selection.json",dict(selected=best,failures=failures))


def classical_stage(output):
    rows = []
    for name,moves in natural_positions():
        state = reconstruct(moves)
        for sample in range(2):
            for budget in (512,2048,3.):
                limit = budget if isinstance(budget,float) else None
                actions = []
                for inc in (False,True):
                    config = Config(nodes=None if limit else budget,seconds=limit,depth=225)
                    start = perf_counter()
                    d = alpha_beta(state,state.legal_actions(),config,np.random.default_rng(0),
                                   pattern_factory=IncrementalPatterns if inc else None)
                    elapsed = perf_counter()-start
                    info = d.diagnostics
                    actions.append((d.action,info["evaluation"],info["pv"],info["nodes"]))
                    rows.append(dict(position=name,incremental=inc,budget=budget,sample=sample,action=d.action,
                                     nodes=info["nodes"],depth=info["completed_depth"],seconds=elapsed))
                if limit is None and actions[0] != actions[1]:
                    raise ValueError(f"AB fixed-budget mismatch {name}: {actions}")
    write_csv(output/"classical_runs.csv",rows)
    medians = [median(r["seconds"] for r in rows if r["incremental"]==inc and r["budget"]==2048) for inc in (False,True)]
    write(output/"classical_selection.json",dict(incremental=medians[1]<medians[0],speedup=medians[0]/medians[1]))


def micro_stage(output):
    positions = {name:reconstruct(moves) for name,moves in natural_positions()}
    states = list(positions.values())
    rows = []
    decision = read(output/"backend_selection.json")
    unavailable = decision["failures"]
    write(output/"runtime.json",dict(python=platform.python_version(),torch=str(torch.__version__),
                                     numpy=np.__version__,gpu=torch.cuda.get_device_name(0),
                                     cpu_threads=torch.get_num_threads(),cuda=torch.version.cuda,
                                     cudnn_tf32=torch.backends.cudnn.allow_tf32,
                                     default_float=str(torch.get_default_dtype())))
    for backend in BACKENDS:
        if backend in unavailable:
            continue
        for model in MODELS:
            infer = inference(model,backend,True)
            requests = [[(state,state.legal_actions())] for state in states]
            for j in range(60):
                infer(requests[j % len(requests)])
            if infer.device.type=="cuda":
                torch.cuda.reset_peak_memory_stats()
                gpu_base = torch.cuda.memory_allocated()
            times = []
            for j in range(240):
                start = perf_counter()
                infer(requests[j % len(requests)])
                times.append(perf_counter()-start)
            gpu = torch.cuda.max_memory_allocated()-gpu_base if infer.device.type=="cuda" else None
            tracemalloc.start()
            try:
                for row in requests:
                    infer(row)
                _,python_peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            rows.append(dict(backend=backend,model=model,calls=len(times),median_ms=1000*median(times),
                             p95_ms=1000*float(np.quantile(times,.95)),evaluations_s=len(times)/sum(times),
                             cuda_incremental_allocated_bytes=gpu,python_peak_bytes=python_peak))
    write_csv(output/"inference_micro.csv",rows)
    controls = []
    for backend in dict.fromkeys(("baseline",decision["selected"]["backend"])):
        for model in MODELS:
            for name in ("early_122","middle_122","natural_tactical"):
                for budget in (*BUDGETS,3.):
                    for sample in range(2):
                        _, row = metrics(positions[name],model,backend,"P0",budget,740+sample)
                        controls.append(dict(backend=backend,model=model,position=name,budget=budget,
                                             timed=isinstance(budget,float),sample=sample,**row))
    write_csv(output/"p0_runs.csv",controls)


def proof_depth(proof):
    if proof.children:
        return 1 + max(proof_depth(child) for _,child in proof.children)
    return 2 if proof.source == "exact" and proof.value == -1 else 1 if proof.source == "exact" else 0


def additional_cases(existing):
    """Choose witness positions by proof type before measuring any models."""
    used = {canonical(reconstruct(c["moves"])) for c in existing.values()}
    with (PHASE/"phase_7c/results/games.csv").open(encoding="utf-8",newline="") as f:
        games = [json.loads(row["moves"]) for row in csv.DictReader(f) if row["cohort"] == "Stochastic"]
    added = {}
    for moves in games:
        for ply in range(9,len(moves)):
            prefix = moves[:ply]
            state = reconstruct(prefix)
            if tactical(state).reason:
                continue
            certificate,_ = vcf(state,seconds=1.,nodes=800,depth=11)
            if certificate is None or proof_depth(certificate) < 7:
                continue
            shallow,_ = vcf(state,seconds=1.,nodes=1200,depth=5)
            key = canonical(state)
            if shallow is None and key not in used:
                if not verify(state,certificate):
                    raise ValueError("Discovered VCF failed independent proof check")
                used.add(key)
                added[f"deep_vcf_{len(added)+1}"] = dict(moves=prefix,goal="forced_win",family="deep_vcf",
                                                      correct=[],witness=asdict(certificate),
                                                      horizon=proof_depth(certificate),witness_only=True)
            if len(added) >= 3:
                break
        if len(added) >= 3:
            break
    patterns = {
        "defender_counterwin":[108,135,109,136,110,137,35,138],
        "defender_double_threat":[108,130,109,131,110,132,35,133],
        "quiet_unknown":[112,0,82,224,146,14],
    }
    for name,moves in patterns.items():
        state = reconstruct(moves)
        own = tactical(state)
        proof,_ = vcf(state,nodes=800,depth=9)
        if proof is not None:
            raise ValueError(f"Counterexample {name} unexpectedly admitted a VCF")
        label = "forced_loss" if own.value == -1 else "unknown"
        added[name] = dict(moves=moves,goal=label,family=name,correct=[])
    for name,case in existing.items():
        if case.get("goal")!="forced_win" or case.get("horizon")!=5 or not case.get("correct"):
            continue
        root = reconstruct(case["moves"])
        certificate,_ = vcf(root,seconds=1.,nodes=2000,depth=9)
        if certificate is None:
            added["bounded_vcf_miss"] = {**case,"derived_from":name,"family":"bounded_vcf_miss"}
            break
    return added


def tactics_stage(output):
    original = read(PHASE/"phase_7b/results/setup.json")["cases"]
    if len(original) != 93:
        raise ValueError(f"Expected 93 Phase 7B cases, found {len(original)}")
    path = output/"tactical_cases.json"
    if not path.exists():
        write(path,dict(original=original,additional=additional_cases(original)))
    cases = read(path)
    with (PHASE/"phase_7b/results/scaling.csv").open(encoding="utf-8",newline="") as f:
        historical_regressions = {r["case_id"] for r in csv.DictReader(f)
                                  if r["budget"]=="4096" and r["mode"]=="p0"
                                  and r["raw_correct"]=="1" and r["correct"]=="0"}
    backend = read(output/"backend_selection.json")["selected"]["backend"]
    saved = output/"tactics_cache"
    saved.mkdir(exist_ok=True)
    rows = []
    proofs = []
    for name,case in (cases["original"] | cases["additional"]).items():
        journal = saved/f"{name}.json"
        if journal.exists():
            record = read(journal)
            rows.extend(record["rows"])
            proofs.extend(record["proofs"])
            continue
        print(f"Tactics {name}",flush=True)
        rows_before,proofs_before = len(rows),len(proofs)
        state = reconstruct(case["moves"])
        good = set(case.get("correct",[]))
        for model in MODELS:
            for budget in (512,3.):
                baseline_hit = None
                variants = ("S0","S1","S2","S3","P0") if name in historical_regressions or (
                    case.get("goal")=="forced_win" and case.get("horizon")==5) else ("S0","S1","S2","S3")
                for variant in variants:
                    path_ = "baseline" if variant in ("S0","P0") else backend
                    d,run = metrics(state,model,path_,variant,budget,73917,audit_proofs=True)
                    info = d.diagnostics
                    p = info.get("proof")
                    valid = p is None or verify(state,p)
                    if not valid:
                        raise ValueError(f"False proof at {name}/{model}/{variant}: {p}")
                    witnesses = info.get("witnesses",())
                    for moves,certificate in witnesses:
                        if not moves:
                            continue
                        board = Board.from_snapshot(state)
                        for action in moves:
                            board.make(action)
                        if not verify(board.snapshot(),certificate):
                            raise ValueError(f"False internal proof at {name}/{model}/{variant}/{moves}: {certificate}")
                        proofs.append(dict(case=name,model=model,variant=variant,budget=budget,
                                           path=moves,certificate=asdict(certificate)))
                    if p is not None:
                        proofs.append(dict(case=name,model=model,variant=variant,budget=budget,
                                           path=[],certificate=asdict(p)))
                    hit = d.action in good if good else None
                    if variant=="S0":
                        baseline_hit = hit
                    rows.append(dict(case=name,model=model,variant=variant,budget=budget,timed=isinstance(budget,float),
                                     family=case.get("family"),goal=case.get("goal"),action=d.action,correct=hit,
                                     historical_regression=name in historical_regressions,
                                     correction=hit is True and baseline_hit is False,
                                     regression=hit is False and baseline_hit is True,
                                     proof_value=p.value if p else None,proof_depth=proof_depth(p) if p else None,
                                     proven_nodes=info.get("proven_nodes",0),proof_verified=valid,
                                     internal_verified=sum(bool(moves) for moves,_ in witnesses),
                                     vcf_seconds=info.get("vcf",{}).get("seconds",0.),
                                     vcf_nodes=info.get("vcf",{}).get("nodes",0),**run))
        write(journal,dict(rows=rows[rows_before:],proofs=proofs[proofs_before:]))
    write_csv(output/"tactical_runs.csv",rows)
    write(output/"proof_certificates.json",proofs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stage",choices=("backend","micro","classical","tactics"),required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.stage == "backend":
        backend_stage(args.output)
    elif args.stage == "micro":
        micro_stage(args.output)
    elif args.stage == "classical":
        classical_stage(args.output)
    else:
        tactics_stage(args.output)


if __name__ == "__main__":
    main()
