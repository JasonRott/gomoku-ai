"""Enhanced DDQN pilot and transition-based continuation of the original baseline."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict,dataclass
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ...core.board import Board
from ...learning.checkpoints import save,validate
from ...learning.neural import device_for
from ...learning.storage import Replay,Transition,augment,encode
from ...learning.train import DEFAULTS,selfplay
from .. import ddqn
from .behavior import POOL,History,classical,probabilities,schedules,source,stage
from .runtime import SLOTS,Stop,archive_log,duration,emit,lock,newest,recovery_slot,verify

MILESTONES=(0,10000,50000,100000,200000,333652,500000,750000,1000000)


@dataclass(frozen=True)
class Features:
    global_context: bool = True
    clip_target: bool = True
    opponents: bool = True
    curriculum: bool = True
    guidance: bool = True
    historical: bool = True
    temperature: float = 50.


class Enhanced:
    def __init__(self,learner,features,seed):
        self.learner,self.features=learner,features
        self.rng={name:np.random.default_rng(child) for name,child in zip(
            ("opponent","role","explore","opponent_moves","replay","d4","history"),
            np.random.SeedSequence(seed).spawn(7),strict=True)}
        self.history=History()
        self.opponents,self.opponent_plies,self.behavior=Counter(),Counter(),Counter()
        self.calls,self.seconds=Counter(),Counter()
        self.loss_sum,self.loss_count=0.,0

    def state_dict(self):
        return dict(streams={k:v.bit_generator.state for k,v in self.rng.items()},
                    history=list(self.history.snapshots),opponents=dict(self.opponents),
                    opponent_plies=dict(self.opponent_plies),behavior=dict(self.behavior),
                    calls=dict(self.calls),seconds=dict(self.seconds),loss_sum=self.loss_sum,
                    loss_count=self.loss_count)

    def restore(self,state):
        for k,v in state["streams"].items():
            self.rng[k].bit_generator.state=v
        self.history.snapshots.extend(state["history"])
        for k in ("opponents","opponent_plies","behavior","calls","seconds"):
            setattr(self,k,Counter(state[k]))
        self.loss_sum,self.loss_count=state["loss_sum"],state["loss_count"]

    def choose_current(self,s,t):
        rng=self.rng["explore"]
        choice=source(*schedules(t,self.features.guidance),rng)
        if choice=="Greedy":
            a=ddqn.policy(self.learner.model,s,s.legal_actions(),rng).action
        elif choice=="Guided":
            a=classical("Pattern",s,rng,self.features.temperature)
        else:
            a=int(rng.choice(s.legal_actions()))
        self.behavior[choice]+=1
        return a,"Current/"+choice

    def episode(self,replay,stats,on_ply=None):
        f=self.features
        rng=self.rng
        learner=self.learner
        name=str(rng["opponent"].choice(POOL,p=probabilities(stats["transitions"],
                 f.historical and bool(self.history.snapshots),f.curriculum,f.opponents)))
        actor=int(rng["role"].choice((1,-1)))
        nodes=int(rng["opponent"].choice((200,500),p=(.8,.2))) if name=="Alpha-Beta" else 200
        frozen=None
        if name=="Historical":
            item=self.history.snapshots[int(rng["history"].integers(len(self.history.snapshots)))]
            frozen=deepcopy(learner.model).requires_grad_(False).eval()
            frozen.load_state_dict(item[1])
        self.opponents[name]+=1
        board=Board()
        losses=[]
        while board.winner is None:
            state=board.snapshot()
            now=perf_counter()
            if name=="Current" or board.player==actor:
                a,label=self.choose_current(state,stats["transitions"])
            elif frozen is not None:
                a=ddqn.policy(frozen,state,state.legal_actions(),rng["opponent_moves"],.05).action
                label="Historical"
            else:
                a=classical(name,state,rng["opponent_moves"],f.temperature,nodes)
                label=name
            self.calls[label]+=1
            self.seconds[label]+=perf_counter()-now
            board.make(a)
            replay.add(Transition(encode(state),a,board.reward(state.player),encode(board.snapshot()),
                                  board.winner is not None))
            stats["transitions"]+=1
            self.opponent_plies[name]+=1   # Includes both seats; grouped by sampled opponent.
            cfg=learner.config
            if stats["transitions"]%cfg.update_every==0 and len(replay.items)>=max(cfg.warmup,cfg.batch):
                indices=rng["replay"].choice(len(replay.items),cfg.batch,replace=False)
                sample=[augment(replay.items[i],int(rng["d4"].integers(8))) for i in indices]
                losses.append(learner.update(sample))
            if f.historical:
                self.history.capture(stats["transitions"],learner.model)
            if on_ply:
                on_ply()
        self.loss_sum+=sum(losses)
        self.loss_count+=len(losses)
        return losses


def run(mode,output,limit,device,source_path=None,features=None,*,progress_seconds=5.,
        recovery_seconds=300.,stop=None,baseline_transitions=None):
    output=output.resolve()
    source_path=source_path.resolve() if source_path else None
    if stop is None:
        stop=Stop()
    emit(f"Initializing {mode}: device={device}, target={limit:,}, output={output}")
    output.mkdir(parents=True,exist_ok=True)
    with lock(output/".training.lock"),stop.signals():
        selected,document=newest(output)
        if selected:
            source_path=selected
        elif any(path.name!=".training.lock" for path in output.iterdir()):
            raise ValueError(f"Existing output has no valid checkpoint: {output}")
        elif source_path:
            if not source_path.name.endswith(".resume.pt"):
                raise ValueError("Expected a trusted .resume.pt checkpoint")
            manifest=source_path.with_name(source_path.name.removesuffix(".resume.pt")+".json")
            document=verify(manifest)
            if baseline_transitions is not None and document["metadata"]["stats"]["transitions"]!=baseline_transitions:
                raise ValueError(f"Expected Original baseline at {baseline_transitions:,} transitions")
        if mode=="original" and source_path is None:
            raise ValueError("Original continuation requires a trusted baseline resume checkpoint")
        return _train(mode,output,limit,device,source_path,document,features,progress_seconds,
                      recovery_seconds,stop)


def _train(mode,output,limit,device,source_path,document,features,progress_seconds,recovery_seconds,stop):
    if source_path:
        emit(f"Loading {source_path.name} at {document['metadata']['stats']['transitions']:,} transitions")
    loaded=torch.load(source_path,map_location="cpu",weights_only=False) if source_path else None
    if loaded:
        validate(loaded["metadata"],"ddqn")
        if loaded["metadata"]!=document["metadata"]:
            raise ValueError("Resume checkpoint metadata differs from its manifest")
    ext=loaded.get("extension") if loaded else None
    if (ext and ext["mode"]!=mode) or (mode=="enhanced" and loaded and not ext):
        raise ValueError("Architecture or training mode does not match resume")
    if mode=="original" and loaded["metadata"].get("architecture","local_v1")!="local_v1":
        raise ValueError("Original continuation requires local_v1")
    if ext and features is not None and asdict(features)!=ext["features"]:
        raise ValueError("Resume requires the original feature configuration")
    features=Features(**ext["features"]) if ext else (features or Features())
    options=dict(DEFAULTS) if not loaded else loaded["metadata"]["config"].copy()
    if mode=="enhanced":
        options.update(global_context=features.global_context,clip_target=features.clip_target)
    cfg=SimpleNamespace(**options)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed)
    rng=np.random.default_rng(cfg.seed)
    learner=ddqn.Learner(cfg,device)
    engine=Enhanced(learner,features,cfg.seed) if mode=="enhanced" else None
    stats=dict(games=0,transitions=0,updates=0,wall_seconds=0.,loss=None)
    replay=Replay(cfg.capacity)
    saved=set()
    original_calls,original_seconds=Counter(),Counter()

    def observe_original(label,elapsed):
        original_calls[label]+=1
        original_seconds[label]+=elapsed

    if loaded:
        learner.model.load_state_dict(loaded["model"])
        learner.target.load_state_dict(loaded["target"])
        learner.optimizer.load_state_dict(loaded["optimizer"])
        stats.update(loaded["metadata"]["stats"])
        learner.updates=stats["updates"]
        replay=loaded["replay"]
        rng.bit_generator.state=loaded["rng"]
        torch.set_rng_state(loaded["cpu_rng"])
        if device.type=="cuda" and loaded["cuda_rng"]:
            torch.cuda.set_rng_state_all(loaded["cuda_rng"])
        if engine:
            engine.restore(ext["enhanced"])
        elif ext:
            original_calls.update(ext.get("original_calls",{}))
            original_seconds.update(ext.get("original_seconds",{}))
        saved=set(ext["milestones"]) if ext else {m for m in MILESTONES if m<stats["transitions"]}
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def checkpoint(name):
        manifest=output/f"{name}.json"
        if name.startswith("transition_") and any(output.glob(f"{name}.*")):
            try:
                verify(manifest)
            except (OSError,ValueError,KeyError,TypeError):
                archive=Path(tempfile.mkdtemp(dir=output,prefix="invalid_milestone_"))
                for file in output.glob(f"{name}.*"):
                    file.replace(archive/file.name)
                emit(f"Preserved unreadable milestone files in {archive.name}")
            else:
                raise FileExistsError(f"Refusing to overwrite valid milestone: {manifest}")
        payload=dict(mode=mode,features=asdict(features),milestones=sorted(saved),
                     enhanced=engine.state_dict() if engine else None)
        if engine is None:
            payload.update(original_calls=dict(original_calls),original_seconds=dict(original_seconds))
        emit(f"Saving checkpoint {name} at {stats['transitions']:,} transitions")
        start=perf_counter()
        save(output,name,"ddqn",cfg,learner,replay,rng,stats,extension=payload)
        emit(f"Saved {name} with SHA-256 manifest ({perf_counter()-start:.1f}s)")

    # A baseline imported exactly at a milestone can be saved there, never backfilled.
    start_t=stats["transitions"]
    log=output/"training.jsonl"
    if loaded:
        archive_log(log,start_t)
        emit(f"Resume ready: {start_t:,} transitions, {stats['games']:,} games, {learner.updates:,} updates")
        if start_t>=limit and source_path==output/"latest.resume.pt":
            emit(f"{mode} training already complete at {start_t:,}/{limit:,}")
            return stats
    else:
        emit("Fresh model initialized from seed "+str(cfg.seed))
        log.touch()
    if start_t in MILESTONES and start_t not in saved:
        saved.add(start_t)
        checkpoint(f"transition_{start_t}")
    started=perf_counter()
    initial_wall=stats["wall_seconds"]
    next_report=started
    next_recovery=started+recovery_seconds
    slot=recovery_slot(output,source_path)
    active_stage=None
    announced_stop=False

    def curriculum(t):
        if not engine:
            return "original"
        if not features.opponents:
            return "Current only"
        return stage(t) if features.curriculum else "A (fixed)"

    def exploration(t):
        if engine:
            return schedules(t,features.guidance)
        return max(.05,1-.95*t/cfg.epsilon_steps),0.

    def peak_bytes():
        return torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0

    def progress(force=False):
        nonlocal next_report,announced_stop
        if stop.requested and not announced_stop:
            emit("Interrupt requested; finishing current game before saving.")
            announced_stop=True
        now=perf_counter()
        if not force and now<next_report:
            return
        next_report=now+progress_seconds
        t=stats["transitions"]
        elapsed=now-started
        rate=(t-start_t)/elapsed if elapsed>0 else 0.
        remaining=max(0,limit-t)/rate if rate>0 else None
        eps,rho=exploration(t)
        loss="--" if stats["loss"] is None else f"{stats['loss']:.5f}"
        emit(f"[{mode}] {t:,}/{limit:,} transitions ({min(1,t/limit):.1%}) | "
             f"games={stats['games']:,} updates={learner.updates:,} loss(last game)={loss} | "
             f"epsilon={eps:.4f} guidance={rho:.4f} stage={active_stage or curriculum(t)} | "
             f"{rate:.1f} trans/s elapsed={duration(elapsed)} ETA={duration(remaining)} | "
             f"GPU peak={peak_bytes()/2**20:.1f} MiB")

    progress(force=True)
    while stats["transitions"]<limit and not stop:
        before=stats["transitions"]
        current_stage=curriculum(before)
        if active_stage!=current_stage:
            if engine:
                emit(f"Curriculum {'initialized' if active_stage is None else 'changed'}: "
                     f"{current_stage} at {before:,} transitions")
            active_stage=current_stage
        losses=(engine.episode(replay,stats,on_ply=progress) if engine else
                selfplay("ddqn",learner,replay,rng,stats,lambda:True,observe=observe_original,
                         on_ply=progress))
        stats["games"]+=1
        wall=perf_counter()-started
        stats.update(updates=learner.updates,wall_seconds=initial_wall+wall,
                     loss=float(np.mean(losses)) if losses else None)
        epsilon,rho=exploration(stats["transitions"])
        row=dict(**stats,epsilon_next=epsilon,guidance_next=rho,stage=stage(before) if engine else "original",
                 transitions_per_second=(stats["transitions"]-start_t)/wall,gpu_peak_bytes=peak_bytes())
        if engine:
            row.update(opponents=dict(engine.opponents),opponent_transitions=dict(engine.opponent_plies),
                       behavior=dict(engine.behavior),policy_calls=dict(engine.calls),
                       policy_seconds=dict(engine.seconds),mean_update_loss=(
                           engine.loss_sum/engine.loss_count if engine.loss_count else None))
        else:
            row.update(behavior=dict(original_calls),policy_calls=dict(original_calls),
                       policy_seconds=dict(original_seconds))
        with log.open("a",encoding="utf8") as file:
            file.write(json.dumps(row)+"\n")
        for milestone in MILESTONES:
            if milestone not in saved and before<milestone<=stats["transitions"]:
                saved.add(milestone)
                checkpoint(f"transition_{milestone}")
        now=perf_counter()
        if now>=next_recovery and not stop and stats["transitions"]<limit:
            checkpoint(SLOTS[slot])
            slot=1-slot
            next_recovery=now+recovery_seconds
    progress(force=True)
    checkpoint("latest")
    emit(f"{mode} training {'interrupted safely' if stats['transitions']<limit else 'complete'} "
         f"at {stats['transitions']:,}/{limit:,} transitions")
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("original","enhanced"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--transitions",required=True,type=int)
    p.add_argument("--device",default="auto")
    p.add_argument("--resume",type=Path,help="Trusted full resume, including Replay")
    p.add_argument("--baseline-transitions",type=int,help=argparse.SUPPRESS)
    p.add_argument("--stop-file",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--progress-seconds",type=float,default=5.)
    p.add_argument("--recovery-seconds",type=float,default=300.)
    for name,value in asdict(Features()).items():
        options=({"action":argparse.BooleanOptionalAction} if isinstance(value,bool) else {"type":float})
        p.add_argument("--"+name.replace("_","-"),**options)
    args=p.parse_args()
    options={k:getattr(args,k) for k in asdict(Features()) if getattr(args,k) is not None}
    if args.transitions<1 or ("temperature" in options and
            (not np.isfinite(options["temperature"]) or options["temperature"]<=0)):
        p.error("Expected positive transition budget and temperature")
    if any(not math.isfinite(n) or n<=0 for n in (args.progress_seconds,args.recovery_seconds)):
        p.error("Progress and recovery intervals must be positive and finite")
    emit(f"Selecting compute device: {args.device}")
    result=run(args.mode,args.output,args.transitions,device_for(args.device),args.resume,
               Features(**options) if options else None,progress_seconds=args.progress_seconds,
               recovery_seconds=args.recovery_seconds,stop=Stop(args.stop_file),
               baseline_transitions=args.baseline_transitions)
    print(json.dumps(result),flush=True)
    return 130 if result["transitions"]<args.transitions else 0


if __name__=="__main__":
    raise SystemExit(main())
