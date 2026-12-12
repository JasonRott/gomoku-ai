"""Function and allocation profiling separated from competitive search timing."""

import argparse
from collections import Counter
import cProfile
import csv
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import pstats
import subprocess
import sys
from time import perf_counter, process_time
import tracemalloc

import numpy as np
import torch

from ..final_integration.registry import Budget, PHASE, decide, evaluator
from ..phase_4a.pilot import write_csv
from ..phase_5.batched import drive, puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_7b.experiment import read, tactical, write

POLICIES = ("t31701-p0","latest-p0","t31701-pv","latest-pv","ab")


def positions(games, core_jobs):
    eligible=[r for r in games if r["cohort"]=="Stochastic"
              and (r["black"],r["white"],int(r["seed"])) in core_jobs
              and r["black"] in POLICIES and r["white"] in POLICIES]
    rich=max(eligible,key=lambda r:len(r["moves"]))
    early=rich["moves"][:4]
    middle=rich["moves"][:min(18,len(rich["moves"])-2)]
    tactics=None
    for r in sorted(eligible,key=lambda x:int(x["game"])):
        for ply in range(8,len(r["moves"])):
            p=r["moves"][:ply]
            if tactical(reconstruct(p)).reason:
                tactics=(r,p)
                break
        if tactics:
            break
    if tactics is None:
        raise ValueError("No naturally occurring tactical example")
    row,witness=tactics
    examples=read(PHASE/"phase_7b/results/setup.json")["cases"]
    return {
        "natural_early":dict(moves=early,source_game=rich["game"]),
        "natural_middle":dict(moves=middle,source_game=rich["game"]),
        "natural_tactical":dict(moves=witness,source_game=row["game"]),
        "fixed_unique_block":dict(moves=examples["unique_block"]["moves"],source_case="unique_block"),
        "fixed_forced3":dict(moves=examples["forced3_01"]["moves"],source_case="forced3_01"),
        "fixed_forced5":dict(moves=examples["forced5_06"]["moves"],source_case="forced5_06"),
    }


def monitor():
    """Device-wide sampling runs only during diagnostics, never during games."""
    try:
        return subprocess.Popen(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits","--loop-ms=250"],
                                stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    except OSError:
        return None


def samples(monitor_process):
    if monitor_process is None:
        return []
    monitor_process.terminate()
    try:
        output,_=monitor_process.communicate(timeout=3)
    except subprocess.TimeoutExpired:
        monitor_process.kill()
        output,_=monitor_process.communicate()
    result=[]
    for line in output.splitlines():
        try:
            util,memory=(int(part.strip()) for part in line.split(","))
        except ValueError:
            continue
        result.append(dict(gpu_percent=util,device_memory_mib=memory))
    return result


def stats_snapshot(policy,device):
    if policy=="ab":
        return {}
    return {k:v for k,v in asdict(evaluator(policy,device).stats).items() if k!="histogram"}


def collect(key,state,budget,device,mode):
    if mode=="callgraph":
        profiler=cProfile.Profile()
    else:
        profiler=None
    if mode=="allocation":
        tracemalloc.start()
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()
        base_memory=torch.cuda.memory_allocated()
    else:
        base_memory=None
    start_stats=stats_snapshot(key,device)
    gpu=monitor() if device=="cuda" and mode=="gpu_sample" else None
    begin, cpu=perf_counter(),process_time()
    try:
        if profiler:
            profiler.enable()
        move=decide(key,state,budget,np.random.default_rng(7),device=device,wall_only=budget.seconds is not None)
    finally:
        if profiler:
            profiler.disable()
        seconds,cpu_seconds=perf_counter()-begin,process_time()-cpu
        utilization=samples(gpu)
        if mode=="allocation":
            _,python_peak=tracemalloc.get_traced_memory()
            tracemalloc.stop()
        else:
            python_peak=None
    deltas={name:round(v-start_stats[name],9) for name,v in stats_snapshot(key,device).items()}
    d=move.diagnostics
    sims,nodes=d.get("simulations"),d.get("nodes")
    neural=d.get("inference_calls",0)
    depths=d.get("tree_depth_distribution",{})
    metrics=dict(mode=mode,policy=key,seconds=seconds,cpu_seconds=cpu_seconds,cpu_core_fraction=cpu_seconds/seconds,
                 action=move.action,simulations=sims,nodes=nodes,
                 evaluations=neural,simulations_s=sims/seconds if sims is not None else None,
                 nodes_s=nodes/seconds if nodes is not None else None,evaluations_s=neural/seconds,
                 max_depth=d.get("completed_depth") if nodes is not None else max(depths,default=0),
                 tree_depth_distribution=depths,deadline_overrun=max(0.,seconds-budget.seconds) if budget.seconds else None,
                 fallback=bool(d.get("fallback")),exact_tactical=bool(d.get("exact_tactical_decision")),
                 exact_returns=d.get("internal_exact",d.get("exact_leaves")),singleton_defenses=d.get("internal_singletons"),
                 terminal_returns=d.get("terminal_leaves"),
                 root_reason=d.get("root_reason"),tt_hits=d.get("tt_hits"),tt_entries=d.get("tt_entries"),
                 expanded=d.get("expanded"),leaves=d.get("leaves"),cutoffs=d.get("cutoffs"),
                 torch_peak_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                 torch_peak_above_start=torch.cuda.max_memory_allocated()-base_memory if base_memory is not None else None,
                 python_peak_bytes=python_peak,inference=deltas,gpu_samples=utilization)
    return metrics,profiler


def function_rows(profiler):
    for (filename,line,name),(primitive,calls,exclusive,inclusive,_) in pstats.Stats(profiler).stats.items():
        source=filename.replace("\\","/")
        if "experiments/" in source:
            source="experiments/"+source.split("experiments/",1)[1]
        elif "/site-packages/" in source:
            source=source.split("/site-packages/",1)[1]
        else:
            source=source.rsplit("/",1)[-1]
        yield dict(source=source,line=line,function=name,primitive_calls=primitive,calls=calls,
                   inclusive_seconds=inclusive,exclusive_seconds=exclusive,
                   inclusive_us_per_primitive=1e6*inclusive/primitive if primitive else None,
                   exclusive_us_per_call=1e6*exclusive/calls if calls else None)


def phases(state,device):
    """Selected inclusive source-line buckets for the generator's inline work."""
    code=puct_requests.__code__
    lines,start=inspect.getsourcelines(puct_requests)
    which={}
    section=None
    for n,line in enumerate(lines,start):
        text=line.strip()
        if text.startswith("active_prior=prior"):
            section="selection"
        if text.startswith("board.make("):
            section=None
        if text.startswith("if child is None"):
            section="expansion"
        if text.startswith("if session is not None:") and len(line)-len(line.lstrip())==16:
            section=None
        if text.startswith("for node, index in reversed(path)"):
            section="backup"
        if text.startswith("completed+=1"):
            section=None
        if section:
            which[n]=section
    times,calls=Counter(),Counter()
    previous=None
    stamp=None

    def trace(frame,event,_):
        nonlocal previous,stamp
        if frame.f_code is not code:
            return None
        now=perf_counter()
        if previous is not None:
            times[previous]+=now-stamp
            calls[previous]+=1
        previous=which.get(frame.f_lineno) if event=="line" else None
        stamp=now
        return trace

    infer=evaluator("t31701-p0",device)
    keys=set()
    duplicates=0
    count=0

    def observed(requests):
        nonlocal duplicates,count
        for s,_ in requests:
            key=s.player,s.cells
            duplicates+=key in keys
            keys.add(key)
            count+=1
        return infer(requests)

    start_time=perf_counter()
    previous_trace=sys.gettrace()
    sys.settrace(trace)
    try:
        drive(puct_requests(state,np.random.default_rng(7),simulations=512,enhanced=True),observed)
    finally:
        sys.settrace(previous_trace)
    return dict(policy="t31701-p0",budget=512,seconds=perf_counter()-start_time,
                buckets={k:dict(line_events=calls[k],inclusive_seconds=v) for k,v in times.items()},
                neural_requests=count,repeated_board_and_player=duplicates)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    w=args.work
    device=read(w/"config.json")["device"]
    torch.set_num_threads(1)
    with (w/"games.csv").open(encoding="utf-8",newline="") as f:
        games=list(csv.DictReader(f))
    for row in games:
        row["moves"]=json.loads(row["moves"])
    core_jobs={tuple(job) for job in read(w/"stochastic_core_schedule.json")["jobs"]}
    boards=positions(games,core_jobs)
    write(w/"profile_positions.json",boards)
    metrics,functions=[],[]
    for name,source in boards.items():
        print(f"Profiling {name}",flush=True)
        state=reconstruct(source["moves"])
        for policy in POLICIES:
            fixed=Budget(nodes=512,depth=225) if policy=="ab" else Budget(simulations=512)
            # Warm weights and CUDA libraries before taking measurements.
            decide(policy,state,Budget(nodes=1,depth=1) if policy=="ab" else Budget(simulations=1),
                   np.random.default_rng(7),device=device)
            for tag,budget in (("fixed512",fixed),("3seconds",Budget(seconds=3.))):
                for mode in ("plain","callgraph"):
                    row,profile=collect(policy,state,budget,device,mode)
                    label=dict(position=name,budget=tag)
                    metrics.append(label|row)
                    if profile:
                        functions.extend(label|dict(policy=policy)|item for item in function_rows(profile))
            if name=="natural_middle":
                row,_=collect(policy,state,fixed,device,"allocation")
                metrics.append(dict(position=name,budget="fixed512")|row)
                if device=="cuda":
                    row,_=collect(policy,state,Budget(seconds=3.),device,"gpu_sample")
                    metrics.append(dict(position=name,budget="3seconds")|row)
    write_csv(w/"profiling_runs.csv",metrics)
    write_csv(w/"profiling_functions.csv",functions)
    write(w/"profiling_inline.json",phases(reconstruct(boards["natural_middle"]["moves"]),device))


if __name__=="__main__":
    main()
