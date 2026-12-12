"""Compare verified frozen DDQN artifacts with common seeded, color-swapped openings."""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ...core.board import Board
from ...learning.checkpoints import load_model
from ...learning.neural import device_for
from ...phase_2.search import Config,POLICIES
from ...phase_6.evaluate import opening,write
from ..ddqn import policy
from ..diagnostics import OPPONENTS,correct_actions,replay
from .runtime import Stop,emit

CONFIG=Config(seconds=None)


def artifacts(folder,device,*,milestones=None):
    result={}
    for path in sorted(folder.glob("transition_*.model.pt")):
        milestone=int(path.name.split(".")[0].split("_")[-1])
        if milestones is not None and milestone not in milestones:
            continue
        manifest=json.loads(path.with_name(f"transition_{milestone}.json").read_text(encoding="utf8"))
        emit(f"Verifying model SHA-256: {path.parent.name}/{path.name}")
        with path.open("rb") as file:
            digest=hashlib.file_digest(file,"sha256").hexdigest()
        if digest!=manifest["sha256"][path.name]:
            raise ValueError(f"Model SHA-256 mismatch: {path}")
        net,metadata=load_model(path,"ddqn",device)
        result[milestone]=(net,dict(path=str(path.resolve()),sha256=digest,**metadata))
    if not result:
        raise ValueError(f"No transition artifacts in {folder}")
    return result


def openings(seed,pairs):
    out=[("empty",0,[])]
    for i in range(pairs):
        for family,code in (("concentrated",1),("uniform",2)):
            rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(code,i)))
            if family=="uniform":
                moves=[a for a,_,_ in opening(rng,False).history]
            else:
                moves=rng.choice([15*r+c for r in range(5,10) for c in range(5,10)],6,
                                 replace=False).tolist()
            out.append((family,i,moves))
    return out


def tactical_positions():
    # Distinct legal positions, including internal gaps, different lines and both seats.
    for i,line in enumerate(((105,106,107,108),(63,78,108,123),(0,16,32,64),(14,28,42,70))):
        stones=(17,38,166,213)
        for task in ("win","block"):
            black,white=(line,stones) if task=="win" else (stones,line)
            moves=[a for pair in zip(black,white,strict=True) for a in pair]
            if i%2:
                moves=[a for pair in zip(white,black,strict=True) for a in pair]+[190]
            board=replay(moves)
            correct=correct_actions(board,task)
            if not correct:
                raise ValueError(f"Invalid tactical fixture {i} {task}")
            yield i,task,board.snapshot(),correct,moves


def match(nets,black,white,start,seed,code,index,swap,*,on_ply=None,searches=None):
    board=replay(start)
    streams=np.random.SeedSequence(seed,spawn_key=(code,index,swap)).spawn(2)
    rngs=[np.random.default_rng(s) for s in streams]
    elapsed=[0.,0.]
    calls=[0,0]
    search_log=[[],[]]
    while board.winner is None:
        s=board.snapshot()
        legal=s.legal_actions()
        seat=int(s.player==-1)
        name=(black,white)[seat]
        now=perf_counter()
        if searches and name in searches:
            decision=POLICIES["Alpha-Beta"](s,legal,searches[name],rngs[seat])
            action=decision.action
            search_log[seat].append([decision.diagnostics["nodes"],decision.diagnostics["completed_depth"]])
        elif name in nets:
            action=policy(nets[name][0],s,legal,rngs[seat]).action
        else:
            action=POLICIES[name](s,legal,CONFIG,rngs[seat]).action
        elapsed[seat]+=perf_counter()-now
        calls[seat]+=1
        board.make(action)
        if on_ply:
            on_ply()
    row=dict(black=black,white=white,winner=board.winner,plies=len(board.history),
                black_calls=calls[0],white_calls=calls[1],black_seconds=elapsed[0],
                white_seconds=elapsed[1],moves=" ".join(str(a) for a,_,_ in board.history))
    if searches is not None:
        row.update(black_search=json.dumps(search_log[0],separators=(",",":")),
                   white_search=json.dumps(search_log[1],separators=(",",":")))
    return row


def summarize(rows):
    by=defaultdict(list)
    for row in rows:
        if row["duplicate"]:
            continue
        for role,sign,other in (("black",1,"white"),("white",-1,"black")):
            by[row["family"],row[role],row[other],role].append(
                (sign*row["winner"],row[role+"_seconds"],row[role+"_calls"]))
    result=[]
    for (family,name,opponent,role),group in sorted(by.items()):
        outcomes,seconds,calls=zip(*group)
        n=len(group)
        result.append(dict(family=family,policy=name,opponent=opponent,role=role,games=n,
                           wins=outcomes.count(1),draws=outcomes.count(0),losses=outcomes.count(-1),
                           win_rate=outcomes.count(1)/n,draw_rate=outcomes.count(0)/n,
                           loss_rate=outcomes.count(-1)/n,
                           expected_return=sum(outcomes)/n,mean_decision_seconds=sum(seconds)/sum(calls)))
    return result


def run(original,enhanced,output,device,seed=406,pairs=3,*,stop=None):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    models={mode:artifacts(folder,device) for mode,folder in
            (("original",original),("enhanced",enhanced))}
    nets={f"{mode}_{m}":item for mode,items in models.items() for m,item in items.items()}
    matchups=[(name,b) for name in nets for b in OPPONENTS]
    matchups.extend((f"original_{m}",f"enhanced_{m}")
                    for m in sorted(models["original"].keys()&models["enhanced"].keys()))
    matchups.extend(combinations(OPPONENTS,2))
    starts=openings(seed,pairs)
    rows=[]
    seen=set()
    total=2*len(starts)*len(matchups)
    next_report=0.
    comparison="preparing matches"

    def progress(force=False):
        nonlocal next_report
        if stop is not None and stop.requested:
            raise KeyboardInterrupt
        now=perf_counter()
        if force or now>=next_report:
            if stop:
                raise KeyboardInterrupt
            emit(f"[evaluation] {len(rows):,}/{total:,} games ({len(rows)/total:.1%}) | {comparison}")
            next_report=now+5.

    for family,index,start in starts:
        code=("empty","concentrated","uniform").index(family)
        for a,b in matchups:
            for swap,(black,white) in enumerate(((a,b),(b,a))):
                comparison=f"{family} #{index+1}: Black {black} vs White {white}"
                progress()
                row=match(nets,black,white,start,seed,code,index,swap,on_ply=progress)
                key=(family,black,white,row["moves"])
                row.update(family=family,opening=index,swap=swap,duplicate=int(key in seen))
                seen.add(key)
                rows.append(row)
    comparison="running tactical tests and writing reports"
    progress(force=True)
    tactical=[]
    for name,(net,_) in nets.items():
        for i,task,state,answers,moves in tactical_positions():
            rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(3,i,int(task=="block"))))
            action=policy(net,state,state.legal_actions(),rng).action
            tactical.append(dict(policy=name,case=i,task=task,role=state.player,
                                 expected=" ".join(map(str,sorted(answers))),
                                 action=action,correct=int(action in answers),
                                 moves=" ".join(map(str,moves))))
    accuracy=[]
    for name in nets:
        for task in ("win","block"):
            scores=[r["correct"] for r in tactical if r["policy"]==name and r["task"]==task]
            accuracy.append(dict(policy=name,task=task,cases=len(scores),accuracy=np.mean(scores)))
    wdl=summarize(rows)
    emit("Fitting Elo in the separate reporting process")
    fit=subprocess.run([sys.executable,"-m",__package__+".plot","--ratings"],
                       input=json.dumps([(*OPPONENTS,*nets),rows]),text=True,
                       stdout=subprocess.PIPE,check=True)
    elo=json.loads(fit.stdout)
    efficiency=[]
    training={}
    for mode,folder in (("original",original),("enhanced",enhanced)):
        training[mode]=[json.loads(line) for line in (folder/"training.jsonl").read_text().splitlines()]
        for m,(_,metadata) in models[mode].items():
            stats=dict(policy=f"{mode}_{m}",milestone=m,**{
                k:metadata["stats"][k] for k in ("transitions","games","updates","wall_seconds","loss")})
            efficiency.append(dict(model=mode,**stats))
            training[mode].append(stats)
        training[mode].sort(key=lambda row:row["transitions"])
    for name,data in (("games",rows),("wdl",wdl),("elo",elo),("tactics",tactical),
                      ("tactical_accuracy",accuracy),("checkpoint_efficiency",efficiency)):
        write(output/f"{name}.csv",data)
    h2h=[row for row in wdl if row["policy"].startswith("original_") and
         row["opponent"].startswith("enhanced_")]
    if h2h:
        write(output/"head_to_head.csv",h2h)
    # In this Windows Conda environment NumPy plotting and PyTorch use different OpenMP runtimes.
    subprocess.run([sys.executable,"-m",__package__+".plot",str(output)],
                   input=json.dumps([training,wdl]),text=True,check=True)
    summary=["# Frozen DDQN comparison","",
             f"Completed games: {len(rows)}; unique within opening family and ordered matchup: {len(seen)}.",
             "Each opening is color-swapped. Rates and Elo use unique games within each family.",
             "The regularized Elo pool is shared by both model families; ratings are relative.",
             "Benchmark return curves equally weight each nonempty family, benchmark and seat.",
             "", "| Policy | Greedy immediate-win accuracy | Unique-block accuracy |",
             "| --- | ---: | ---: |"]
    for name in nets:
        win,block=[r["accuracy"] for r in accuracy if r["policy"]==name]
        summary.append(f"| {name} | {win:.0%} | {block:.0%} |")
    if h2h:
        final=max(models["original"].keys()&models["enhanced"].keys())
        summary.extend(("",f"## Original vs Enhanced at the shared {final:,}-transition milestone","",
                        "| Opening family | Games | Original W/D/L | Original mean return |",
                        "| --- | ---: | ---: | ---: |"))
        for family in ("empty","concentrated","uniform"):
            outcomes=[r["winner"]*(1 if r["black"]==f"original_{final}" else -1)
                      for r in rows if r["family"]==family and not r["duplicate"] and
                      {r["black"],r["white"]}=={f"original_{final}",f"enhanced_{final}"}]
            counts="/".join(str(outcomes.count(x)) for x in (1,0,-1))
            summary.append(f"| {family} | {len(outcomes)} | {counts} | {np.mean(outcomes):+.3f} |")
    (output/"summary.md").write_text("\n".join(summary)+"\n",encoding="utf8")
    settings=dict(seed=seed,pairs=pairs,device=str(device),models={k:v[1] for k,v in nets.items()},
                  classical_config=vars(CONFIG),openings=starts,rating="mean 1000, ridge 0.001")
    (output/"complete.json").write_text(json.dumps(settings,indent=2)+"\n",encoding="utf8")
    emit(f"Evaluation complete: {len(rows):,} games; reports in {output}")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("original","enhanced","output"):
        parser.add_argument("--"+option,type=Path,required=True)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--seed",type=int,default=406)
    parser.add_argument("--pairs",type=int,default=3)
    parser.add_argument("--stop-file",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.pairs<1:
        parser.error("--pairs must be positive")
    stop=Stop(args.stop_file)
    try:
        with stop.signals():
            run(args.original,args.enhanced,args.output,device_for(args.device),args.seed,args.pairs,stop=stop)
    except KeyboardInterrupt:
        emit("Evaluation interrupted; incomplete outputs left in the staging directory.")
        raise SystemExit(130) from None
