"""Bounded or formal training CLI with game-boundary resume checkpoints."""
import argparse
import json
from pathlib import Path
import signal
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..core.board import Board
from ..phase_3 import ddqn
from ..phase_5 import az
from .checkpoints import save,validate
from .neural import device_for
from .storage import Position,Replay,Transition,encode

ROOT=Path(__file__).resolve().parents[1]
DEFAULTS=dict(width=64,blocks=4,lr=1e-4,batch=256,capacity=200000,warmup=5000,target_every=1000,
              update_every=4,epsilon_steps=500000,simulations=64,round_games=20,round_updates=100,
              temperature_plies=20,l2=1e-4,seed=404)
MILESTONES={"ddqn":(0,100,500,1000,2000,5000,10000),"az":(0,20,100,200,500,1000)}
PILOTS={"ddqn":dict(batch=16,warmup=16,capacity=2048,target_every=4),
        "az":dict(batch=16,capacity=2048,round_games=1,round_updates=4,simulations=4)}


def selfplay(kind,learner,replay,rng,stats,can_update,*,observe=None,on_ply=None):
    cfg=learner.config
    board=Board()
    pending=[]
    losses=[]
    while board.winner is None:
        s=board.snapshot()
        packed=encode(s)
        if kind=="ddqn":
            epsilon=max(.05,1-.95*stats["transitions"]/cfg.epsilon_steps)
            started=perf_counter() if observe else None
            decision=ddqn.policy(learner.model,s,s.legal_actions(),rng,epsilon)
            if observe:
                observe("Greedy" if "q_values" in decision.diagnostics else "Random",
                        perf_counter()-started)
            a=decision.action
        else:
            decision=az.puct(learner.model,s,rng,simulations=cfg.simulations,noise=True,
                             temperature=len(pending)<cfg.temperature_plies)
            a=decision.action
            pi=np.array([decision.diagnostics["visits"].get(i,0) for i in range(225)],dtype=np.float32)
            pi/=pi.sum()
            pending.append((packed,pi.tobytes(),s.player))
        board.make(a)
        stats["transitions"]+=1
        if kind=="ddqn":
            replay.add(Transition(packed,a,board.reward(s.player),encode(board.snapshot()),board.winner is not None))
            if (len(replay.items)>=max(cfg.batch,cfg.warmup)
                    and stats["transitions"]%cfg.update_every==0 and can_update()):
                losses.append(learner.update(replay.batch(cfg.batch,rng)))
        if on_ply:
            on_ply()
    for s,pi,p in pending:
        replay.add(Position(s,pi,board.reward(p)))
    return losses


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("ddqn","az"))
    parser.add_argument("--device",default="auto")
    parser.add_argument("--games",type=int)
    parser.add_argument("--transitions",type=int)
    parser.add_argument("--gradient-steps",type=int)
    parser.add_argument("--output",type=Path)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--resume",type=Path,help="Trusted full resume checkpoint only")
    source.add_argument("--warm-start",type=Path,help="Weights-only model, fresh optimizer and replay")
    parser.add_argument("--pilot",action="store_true")
    for name,value in DEFAULTS.items():
        parser.add_argument("--"+name.replace("_","-"),type=type(value))
    args=parser.parse_args()
    kind=args.kind
    device=device_for(args.device)
    torch.set_num_threads(2)
    output=args.output or ROOT/"runs"/("pilot" if args.pilot else "formal")/kind
    output.mkdir(parents=True,exist_ok=True)
    loaded=torch.load(args.resume,map_location="cpu",weights_only=False) if args.resume else (
        torch.load(args.warm_start,map_location="cpu",weights_only=True) if args.warm_start else None)
    options=dict(DEFAULTS)
    if args.pilot:
        options.update(PILOTS[kind])
    if loaded:
        validate(loaded["metadata"],kind)
        if args.resume:
            options.update(loaded["metadata"]["config"])
        else:
            options.update({k:loaded["metadata"]["config"][k] for k in ("width","blocks")})
    for k in options:
        v=getattr(args,k)
        if v is not None:
            if args.resume and v!=options[k]:
                parser.error(f"Resume requires original {k}")
            options[k]=v
    cfg=SimpleNamespace(**options)
    if cfg.capacity<cfg.batch or min(cfg.width,cfg.batch,cfg.target_every,cfg.update_every,
                                    cfg.epsilon_steps,cfg.simulations,cfg.round_games,cfg.round_updates)<1:
        parser.error("Invalid training configuration")
    torch.manual_seed(cfg.seed)
    rng=np.random.default_rng(cfg.seed)
    learner=(ddqn if kind=="ddqn" else az).Learner(cfg,device)
    stats=dict(games=0,transitions=0,updates=0,wall_seconds=0.,round_games=0,pending_updates=0,loss=None)
    replay=Replay(cfg.capacity)
    if loaded:
        learner.model.load_state_dict(loaded["model"])
        if kind=="ddqn":
            learner.target.load_state_dict(loaded.get("target",loaded["model"]))
        if args.resume:
            learner.optimizer.load_state_dict(loaded["optimizer"])
            stats.update(loaded["metadata"]["stats"])
            learner.updates=stats["updates"]
            replay=loaded["replay"]
            rng.bit_generator.state=loaded["rng"]
            torch.set_rng_state(loaded["cpu_rng"])
            if device.type=="cuda" and loaded["cuda_rng"]:
                torch.cuda.set_rng_state_all(loaded["cuda_rng"])
    stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,request_stop)
    cap=args.games if args.games is not None else ((2 if kind=="ddqn" else 1) if args.pilot else MILESTONES[kind][-1])
    started=perf_counter()
    initial_wall=stats["wall_seconds"]
    initial_moves=stats["transitions"]
    def can_update():
        return args.gradient_steps is None or learner.updates<args.gradient_steps
    def checkpoint(name):
        save(output,name,kind,cfg,learner,replay,rng,stats)

    def drain_updates(losses):
        while stats["pending_updates"] and can_update():
            losses.append(learner.update(replay.batch(cfg.batch,rng)))
            stats["pending_updates"]-=1

    def log(losses):
        elapsed=perf_counter()-started
        stats.update(updates=learner.updates,wall_seconds=initial_wall+elapsed,
                     loss=float(np.mean(losses)) if losses else None)
        row=dict(**stats,transitions_per_second=(stats["transitions"]-initial_moves)/elapsed,
                 gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
                 device=str(device))
        with (output/"training.jsonl").open("a",encoding="utf8") as file:
            file.write(json.dumps(row)+"\n")
        print(json.dumps(row),flush=True)

    if stats["games"]==0:
        checkpoint("game_0")
    if stats["pending_updates"] and can_update():
        losses=[]
        drain_updates(losses)
        log(losses)
    while (stats["games"]<cap and not stop and can_update()
           and (args.transitions is None or stats["transitions"]<args.transitions)):
        losses=selfplay(kind,learner,replay,rng,stats,can_update)
        stats["games"]+=1
        if kind=="az":
            stats["round_games"]+=1
            if stats["round_games"]==cfg.round_games:
                if len(replay.items)>=cfg.batch:
                    stats["pending_updates"]=cfg.round_updates
                    drain_updates(losses)
                stats["round_games"]=0
        log(losses)
        if stats["games"] in MILESTONES[kind]:
            checkpoint(f"game_{stats['games']}")
    checkpoint("latest")


if __name__=="__main__":
    main()
