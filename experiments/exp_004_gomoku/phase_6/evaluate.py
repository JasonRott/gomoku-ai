"""Paired openings, per-seat costs, and relative Elo for a fixed benchmark pool."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from ..core.board import Board
from ..phase_2.search import Config, POLICIES
from .policies import NAMES, decide, model


def opening(rng,pilot):
    b=Board()
    if pilot:
        # Both colors have no five in this striped board, so any prefix is legal.
        colors=[[],[]]
        for a in range(225):
            r,c=divmod(a,15)
            colors[(r+2*c)%4>=2].append(a)
        for color in colors:
            rng.shuffle(color)
        for i in range(110):
            b.make(colors[0][i])
            b.make(colors[1][i])
    else:
        for _ in range(6):
            b.make(int(rng.choice(b.legal_actions())))
    return b


def ratings(names,rows):
    ids={name:i for i,name in enumerate(names)}
    games=Counter((ids[r["black"]],ids[r["white"]],r["winner"]) for r in rows)
    def objective(x):
        loss=.001/2*np.dot(x,x)
        for (i,j,w),n in games.items():
            z=x[i]-x[j]
            loss+=n/len(rows)*(np.logaddexp(0,z)-(1+w)/2*z)
        return loss
    x=minimize(objective,np.zeros(len(names)),method="BFGS",tol=1e-8).x
    return dict(zip(names,1000+400/np.log(10)*(x-x.mean())))


def write(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ddqn",required=True)
    parser.add_argument("--az",required=True)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seconds",type=float,default=.05)
    parser.add_argument("--simulations",type=int,default=1024)
    parser.add_argument("--openings",type=int,default=2)
    parser.add_argument("--replications",type=int,default=1)
    parser.add_argument("--seed",type=int,default=406)
    parser.add_argument("--focus",choices=NAMES[1:],help="Evaluate only this policy against the fixed pool")
    parser.add_argument("--pilot",action="store_true")
    args=parser.parse_args()
    if min(args.seconds,args.simulations,args.openings,args.replications)<=0:
        parser.error("Budgets and replication counts must be positive")
    options=dict(device=args.device,ddqn_path=args.ddqn,az_path=args.az,simulations=args.simulations)
    metadata={k:model(path,args.device,k)[1] for k,path in (("ddqn",args.ddqn),("az",args.az))}
    cfg=Config(nodes=None,seconds=args.seconds,depth=8)
    args.output.mkdir(parents=True,exist_ok=True)
    names=NAMES[1:]
    rows,decisions,starts=[],[],[]
    for rep in range(args.replications):
        for start in range(args.openings):
            moves=[a for a,_,_ in opening(np.random.default_rng(
                np.random.SeedSequence(args.seed,spawn_key=(rep,start))),args.pilot).history]
            starts.append(dict(rep=rep,opening=start,moves=moves))
            for i,(a,b) in enumerate(combinations(names,2)):
                if args.focus and args.focus not in (a,b):
                    continue
                for pair,(black,white) in enumerate(((a,b),(b,a))):
                    board=Board()
                    for move in moves:
                        board.make(move)
                    rng={p:np.random.default_rng(np.random.SeedSequence(args.seed,
                         spawn_key=(rep,start,i,pair,int(p==-1)))) for p in (1,-1)}
                    game=len(rows)
                    while board.winner is None:
                        player=board.player
                        name=black if player==1 else white
                        time=perf_counter()
                        d=decide(name,board.snapshot(),cfg,rng[player],**options)
                        elapsed=perf_counter()-time
                        board.make(d.action)
                        decisions.append(dict(game=game,ply=len(board.history),player=player,policy=name,
                                              seconds=elapsed,inference_seconds=d.diagnostics.get("inference_seconds",0),
                                              nodes=d.diagnostics.get("nodes",0),simulations=d.diagnostics.get("simulations",0)))
                    rows.append(dict(game=game,rep=rep,opening=start,black=black,white=white,winner=board.winner))
    summary=[]
    for name in names:
        for role,sign in (("black",1),("white",-1)):
            values=[r["winner"]*sign for r in rows if r[role]==name]
            if values:
                summary.append(dict(policy=name,role=role,games=len(values),win=values.count(1)/len(values),
                                    draw=values.count(0)/len(values),loss=values.count(-1)/len(values)))
    tactics=[]
    for name in names:
        for case,moves,expected in (("win",[0,30,1,31,2,32,3,45],4),
                                    ("block",[30,0,31,1,32,2,45,3],4)):
            b=Board()
            for a in moves:
                b.make(a)
            actual=decide(name,b.snapshot(),cfg,np.random.default_rng(args.seed),**options).action
            tactics.append(dict(policy=name,case=case,expected=expected,chosen=actual,correct=int(actual==expected)))
    for name,data in (("games",rows),("decisions",decisions),("wdl",summary),("tactics",tactics),
                      ("elo",[dict(policy=k,elo=v) for k,v in ratings(names,rows).items()])):
        write(args.output/f"{name}.csv",data)
    settings=dict(vars(args),output=str(args.output),models=metadata,opening_moves=starts,
                  rating="Mean Elo=1000, ridge 0.001 on natural log rating; draws scored 0.5")
    (args.output/"config.json").write_text(json.dumps(settings,indent=2)+"\n",encoding="utf8")
    print(f"{len(rows)} games, {len(decisions)} decisions")


if __name__=="__main__":
    main()
