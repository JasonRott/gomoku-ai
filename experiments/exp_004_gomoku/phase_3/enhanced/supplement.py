"""Complete the Phase 3 policy pool using the published evaluation's openings and seeds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys

import torch

from ...core.board import Board,full_scan
from ...learning.neural import device_for
from ...phase_2.search import Config
from ...phase_6.evaluate import write
from ..diagnostics import OPPONENTS
from .evaluate import CONFIG,artifacts,match,openings,summarize
from .runtime import emit,lock

HERE=Path(__file__).parent
SOURCE=HERE/"results"/"formal_evaluation"
SELECTED={"original":(333652,750000,1000000),"enhanced":(333652,500000,750000,1000000)}
SEARCHES={f"AB{n}":Config(depth=4,nodes=n,radius=2,seconds=None) for n in (200,1000,10000)}
FAMILIES=("empty","concentrated","uniform")


def init(root,device,threads=1):
    global nets
    torch.set_num_threads(threads)
    nets={}
    for mode,milestones in SELECTED.items():
        loaded=artifacts(root/mode,device_for(device),milestones=milestones)
        if loaded.keys()!=set(milestones):
            raise ValueError(f"Missing {mode} milestones: {set(milestones)-loaded.keys()}")
        for m,(net,metadata) in loaded.items():
            nets[f"{mode}_{m}"]=(net,metadata)


def play(item):
    family,index,start,a,b,swap,seed=item
    black,white=(a,b) if not swap else (b,a)
    row=match(nets,black,white,start,seed,FAMILIES.index(family),index,swap,searches=SEARCHES)
    return dict(**row,family=family,opening=index,swap=swap,source="supplement")


def key(row):
    return row["family"],int(row["opening"]),row["black"],row["white"]


def reused_rows(source):
    with (source/"games.csv").open(encoding="utf8",newline="") as file:
        for row in csv.DictReader(file):
            for k in ("winner","plies","black_calls","white_calls","opening","swap"):
                row[k]=int(row[k])
            for k in ("black_seconds","white_seconds"):
                row[k]=float(row[k])
            row.pop("duplicate")
            yield dict(**row,black_search="[]",white_search="[]",source="formal")


def validate(row,start):
    moves=list(map(int,row["moves"].split()))
    if moves[:len(start)]!=start or len(moves)!=row["plies"]:
        raise ValueError("Opening or length mismatch")
    board=Board()
    for action in moves:
        board.make(action)
    if (board.winner is None or board.winner!=row["winner"] or
            full_scan(board.cells,board.size)!=board.winner):
        raise ValueError("Terminal outcome mismatch")
    for role in ("black","white"):
        search=json.loads(row[role+"_search"])
        budget=SEARCHES.get(row[role])
        if budget and (len(search)!=row[role+"_calls"] or
                       any(not (0<=n<=budget.nodes and 0<=d<=budget.depth) for n,d in search)):
            raise ValueError("Invalid search diagnostics")


def reports(output,rows,names,manifest):
    wdl=summarize(rows)
    matchups={}
    for row in rows:
        if row["duplicate"]:
            continue
        for side,other,sign in (("black","white",1),("white","black",-1)):
            matchups.setdefault((row["family"],row[side],row[other]),[]).append(
                (sign*row["winner"],row["plies"]))
    matrix=[]
    for family in FAMILIES:
        for a in names:
            scores={"family":family,"policy":a}
            for b in names:
                results=matchups.get((family,a,b),[])
                scores[b]=sum((1+w)/2 for w,_ in results)/len(results) if results else ""
            matrix.append(scores)
    for record in wdl:
        relevant=[r for r in rows if not r["duplicate"] and r["family"]==record["family"] and
                  r[record["role"]]==record["policy"] and
                  r["white" if record["role"]=="black" else "black"]==record["opponent"]]
        record["mean_plies"]=sum(r["plies"] for r in relevant)/len(relevant)
        pairs=[pair for r in relevant for pair in json.loads(r[record["role"]+"_search"])]
        record["mean_nodes"]=sum(p[0] for p in pairs)/len(pairs) if pairs else ""
        record["mean_completed_depth"]=sum(p[1] for p in pairs)/len(pairs) if pairs else ""
    fit=subprocess.run([sys.executable,"-m",__package__+".plot","--ratings"],
                       input=json.dumps([names,rows]),text=True,capture_output=True)
    if fit.returncode:
        raise RuntimeError(f"Elo subprocess failed: {fit.stderr}")
    for name,data in (("games",rows),("wdl",wdl),("matrix",matrix),("elo",json.loads(fit.stdout))):
        write(output/f"{name}.csv",data)
    subprocess.run([sys.executable,"-m",__package__+".plot","--matrix",str(output)],
                   input=json.dumps([names,matrix]),text=True,check=True)
    (output/"complete.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")


def run(root,output,device,workers,source=SOURCE):
    committed=json.loads((source/"complete.json").read_text(encoding="utf8"))
    starts=[tuple(row) for row in committed["openings"]]
    seed=committed["seed"]
    if starts!=openings(seed,committed["pairs"]) or json.dumps(committed["classical_config"],sort_keys=True)!=json.dumps(vars(CONFIG),sort_keys=True):
        raise ValueError("Published opening or Classical configuration differs")
    init(root,device)
    for name,(_,meta) in nets.items():
        old=committed["models"][name]
        if any(meta[k]!=old[k] for k in ("sha256","rules","kind","config")):
            raise ValueError(f"Published model differs: {name}")
    names=[*nets,*SEARCHES,*OPPONENTS]
    manifest=dict(seed=seed,openings=starts,models={name:committed["models"][name] for name in nets},
                  classical_config=vars(CONFIG),searches={k:vars(v) for k,v in SEARCHES.items()},
                  device=device,workers=workers,torch=str(torch.__version__),
                  source_commit="da9b9da72ce656798d3c194fd0bc093f1075ced5",
                  source_games_sha256=hashlib.sha256((source/"games.csv").read_bytes()).hexdigest(),
                  elo=committed["rating"])
    config=output/"run_config.json"
    normalized=json.loads(json.dumps(manifest))
    if config.exists() and json.loads(config.read_text())!=normalized:
        raise ValueError("Resume configuration differs")
    config.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")
    tasks={}
    old={key(row):row for row in reused_rows(source)}
    rows={}
    for family,index,start in starts:
        for a,b in combinations(names,2):
            for swap,(black,white) in enumerate(((a,b),(b,a))):
                k=(family,index,black,white)
                if k in old:
                    row=old[k]
                    if row["swap"]!=swap:
                        raise ValueError("Seat seed mismatch for reused policy")
                    validate(row,start)
                    rows[k]=row
                else:
                    tasks[k]=(family,index,start,a,b,swap,seed)
    saved=output/"new_games.jsonl"
    if saved.exists():
        for line in saved.read_text(encoding="utf8").splitlines():
            row=json.loads(line)
            k=key(row)
            if k not in tasks:
                raise ValueError(f"Unexpected or duplicate saved game: {k}")
            validate(row,tasks.pop(k)[2])
            rows[k]=row
    total=len(tasks)+len(rows)
    emit(f"Supplement: {len(rows)}/{total} ready, {len(tasks)} remaining")
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(root,device)) as pool:
        # Schedule expensive games first to reduce the slow tail.
        order=sorted(tasks,key=lambda k:max((SEARCHES[n].nodes for n in k[2:] if n in SEARCHES),default=0),reverse=True)
        futures={pool.submit(play,tasks[k]):k for k in order}
        with saved.open("a",encoding="utf8") as file:
            for future in as_completed(futures):
                k=futures[future]
                row=future.result()
                validate(row,tasks[k][2])
                file.write(json.dumps(row)+"\n")
                file.flush()
                rows[k]=row
                emit(f"{len(rows)}/{total} | {row['family']} #{row['opening']+1} | {row['black']} vs {row['white']}")
    seen=set()
    ordered=[]
    for k,row in sorted(rows.items()):
        signature=(row["family"],row["black"],row["white"],row["moves"])
        row["duplicate"]=int(signature in seen)
        seen.add(signature)
        # Keep a consistent schema even when existing and newly played rows have different field order.
        ordered.append(row)
    reports(output,ordered,names,manifest)
    emit(f"Complete: {len(rows)} games, {len(seen)} unique, {sum(r['source']=='formal' for r in ordered)} reused")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with lock(args.output/".supplement.lock"):
        if (args.output/"complete.json").exists():
            raise FileExistsError("Supplement already complete")
        run(args.root,args.output,args.device,args.workers)
