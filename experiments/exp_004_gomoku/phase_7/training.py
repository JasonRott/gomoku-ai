"""Round-transactional Phase 7 training and recovery."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from ..learning.checkpoints import load_model, save
from ..learning.neural import device_for
from ..learning.storage import Replay
from ..phase_3.enhanced.runtime import SLOTS, Stop, archive_log, duration, emit, lock, newest, recovery_slot, verify
from ..phase_5.batched import BatchInference, InferenceStats
from ..phase_5.enhanced.experiment import RESULTS, TEACHER, TEACHER_SHA
from ..phase_5.selfplay import StopRound
from .learning import Learner, transform, update_credit
from .play import FAMILIES, OPPONENTS, WEIGHTS, round_games


MODE="phase7_search_distilled_ddqn_v1"
STREAMS=("opening","opponent","color","action","search","replay","d4")
INIT_SEED=710005


@dataclass(frozen=True)
class Settings:
    curriculum_seconds: float
    smoke: bool=False
    seed: int=INIT_SEED
    width: int=64
    blocks: int=4
    global_context: bool=True
    lr: float=1e-4
    batch: int=256
    capacity: int=200000
    warmup: int=5000
    simulations: int=512
    round_games: int=20
    target_every: int=1000
    recovery_seconds: int=300
    archive_seconds: int=1800
    inference_batch: int=20
    update_every: int=4
    gamma: int=1
    policy_coefficient: float=.1
    temperature: float=.2
    cpuct: float=1.5
    radius: int=2
    noise_alpha: float=.03
    noise_weight: float=.25
    temperature_plies: int=20
    opponent_epsilon: float=.05
    az_simulations: int=128
    alphabeta_nodes: int=500
    history_limit: int=6


def make_streams(seed,saved=None):
    streams={k:np.random.default_rng(s) for k,s in zip(STREAMS,np.random.SeedSequence(seed).spawn(len(STREAMS)),strict=True)}
    if saved is not None:
        for key in STREAMS:
            streams[key].bit_generator.state=saved[key]
    return streams


def states(streams):
    return {key:rng.bit_generator.state for key,rng in streams.items()}


def write_json(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def append(path,rows):
    with path.open("a",encoding="utf-8",newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row,separators=(",",":"))+"\n")


def verified_models(az_dir,device):
    base=verify(TEACHER.with_name("transition_1000000.json"))
    expected=json.loads((RESULTS/"enhanced/checkpoint_manifest.json").read_text(encoding="utf-8"))["transition_26256"]
    az_doc=verify(az_dir/"transition_26256.json")
    if base["sha256"][TEACHER.name]!=TEACHER_SHA or az_doc!=expected:
        raise ValueError("Frozen checkpoint does not match published SHA-256 and metadata")
    online,_=load_model(TEACHER,"ddqn",device)
    frozen,_=load_model(TEACHER,"ddqn",device)
    az,_=load_model(az_dir/"transition_26256.model.pt","az",device)
    if online.architecture!="global_context_v1" or az.architecture!="az_global_context_v1":
        raise ValueError("Unexpected frozen model architecture")
    return online,frozen,BatchInference(az),dict(ddqn=base,az=az_doc)


def historical_model(path,device):
    # Network construction must not consume the training RNG when restoring the pool.
    with torch.random.fork_rng(devices=[]):
        return load_model(path,"ddqn",device)[0]


def train(output,az_dir,device,limit,*,smoke=False,round_limit=None,resume=True):
    output=output.resolve()
    for frozen_path in (TEACHER.parent.resolve(),az_dir.resolve()):
        if output==frozen_path or output in frozen_path.parents or frozen_path in output.parents:
            raise ValueError("Phase 7 output must be separate from frozen model storage")
    output.mkdir(parents=True,exist_ok=True)
    stop=Stop(output/"STOP")
    with lock(output/".training.lock"),stop.signals():
        return _train(output,az_dir,device,limit,smoke,round_limit,resume,stop)


def _train(output,az_dir,device,limit,smoke,round_limit,resume,stop):
    if stop:
        raise RuntimeError("Remove the existing STOP file before resuming")
    settings_path=output/"config.json"
    if settings_path.exists():
        previous=json.loads(settings_path.read_text(encoding="utf-8"))
        horizon=previous["settings"]["curriculum_seconds"]
    else:
        previous=None
        horizon=limit
    cfg=Settings(horizon,smoke,warmup=32 if smoke else 5000,simulations=8 if smoke else 512,
                 target_every=4 if smoke else 1000,batch=32 if smoke else 256,
                 archive_seconds=1 if smoke else 1800)
    online,frozen,az,manifests=verified_models(az_dir,device)
    config=dict(mode=MODE,settings=asdict(cfg),sources=manifests,device=str(device),
                opponent_pool=dict(zip(OPPONENTS,WEIGHTS)),initial_a=dict(zip(FAMILIES,(.4,.3,.3))),
                initial_b=dict(zip(FAMILIES,(.7,.15,.15))))
    if previous is not None and previous!=config:
        raise ValueError("Training configuration or frozen inputs differ from the existing run")
    source,_=newest(output)
    if source is None and (list(output.glob("*.resume.pt")) or (output/"games.jsonl").exists()):
        raise ValueError("Run contains artifacts but has no valid checkpoint")
    if source is not None and (not resume or previous is None):
        raise ValueError("Recovery requires the matching existing configuration")
    learner=Learner(online,cfg)
    replay=Replay(cfg.capacity)
    streams=make_streams(cfg.seed)
    stats=dict(games=0,transitions=0,updates=0,version=0,active_seconds=0.,credit=0,rounds=0,
               last_recovery=0.,last_archive=0.)
    pool=[]
    fingerprints=set()
    trajectories=set()
    receipt_path=output/"accounting.json"
    if source is not None:
        full=torch.load(source,map_location="cpu",weights_only=False)
        extension=full["extension"]
        if extension["mode"]!=MODE or full["metadata"]["config"]!=asdict(cfg):
            raise ValueError("Checkpoint is outside this Phase 7 training run")
        learner.model.load_state_dict(full["model"])
        learner.target.load_state_dict(full["target"])
        learner.optimizer.load_state_dict(full["optimizer"])
        stats=full["metadata"]["stats"]
        learner.updates=stats["updates"]
        replay=full["replay"]
        if replay.capacity!=cfg.capacity or len(replay.items)!=min(cfg.capacity,stats["transitions"]):
            raise ValueError("Checkpoint Replay does not match training counts")
        streams=make_streams(cfg.seed,extension["streams"])
        torch.set_rng_state(full["cpu_rng"])
        if device.type=="cuda" and full["cuda_rng"]:
            torch.cuda.set_rng_state_all(full["cuda_rng"])
        pool,fingerprints,trajectories=(extension[k] for k in ("pool","fingerprints","trajectories"))
        if receipt_path.exists():
            receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt["transitions"]==stats["transitions"]:
                stats["active_seconds"]=max(stats["active_seconds"],receipt["active_seconds"])
        emit(f"Resumed {source.name}, {stats['games']} games, {stats['updates']} updates")
        del full
    else:
        torch.manual_seed(cfg.seed)
        emit("Initialized Online and Target from verified frozen DDQN 1M; fresh Adam and Replay")
    history={}
    for name in pool:
        verify(output/f"{name}.json")
        history[name]=historical_model(output/f"{name}.model.pt",device)
    write_json(settings_path,config)
    games_log=output/"games.jsonl"
    rounds_log=output/"training.jsonl"
    for path in (games_log,rounds_log):
        archive_log(path,stats["transitions"])
    base=stats["active_seconds"]
    initial_round=stats["rounds"]
    started=perf_counter()
    slot=recovery_slot(output,source)

    def elapsed():
        return base+perf_counter()-started

    def checkpoint(name):
        stats["active_seconds"]=elapsed()
        mark=perf_counter()
        emit(f"Saving {name} at safe round boundary")
        save(output,name,"ddqn",cfg,learner,replay,streams["action"],dict(stats),
             extension=dict(mode=MODE,streams=states(streams),pool=pool,fingerprints=fingerprints,
                            trajectories=trajectories))
        verify(output/f"{name}.json")
        now=elapsed()
        write_json(receipt_path,dict(checkpoint=name,transitions=stats["transitions"],active_seconds=now,
                                    checkpoint_seconds=perf_counter()-mark))
        emit(f"Saved {name} at {duration(now)} active")

    def pulse(phase,detail=""):
        active=elapsed()
        rates=3600/max(active,1e-6)
        diag=dict(phase=phase,active_seconds=active,limit_seconds=limit,games=stats["games"],
                  transitions=stats["transitions"],updates=stats["updates"],version=stats["version"],
                  games_hour=stats["games"]*rates,transitions_hour=stats["transitions"]*rates,
                  updates_hour=stats["updates"]*rates,detail=detail)
        write_json(output/"status.json",diag)
        emit(f"{phase} | {stats['games']} games | {stats['transitions']} transitions | {stats['updates']} updates | "
             f"{diag['games_hour']:.1f} games/h, {diag['transitions_hour']:.0f} transitions/h, "
             f"{diag['updates_hour']:.0f} updates/h | active {duration(active)}, ETA {duration(max(0,limit-active))} {detail}")

    if source is None:
        checkpoint(SLOTS[slot])
        slot=1-slot
    while not stop and elapsed()<limit and (round_limit is None or stats["rounds"]-initial_round<round_limit):
        rng_before=states(streams)
        late=elapsed()>=cfg.curriculum_seconds/2
        learner.model.eval()
        az.stats=InferenceStats()
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats(device)
        pulse("self_play",f"batch={cfg.inference_batch} simulations={cfg.simulations}, {'B' if late else 'A'}")
        try:
            game_rows,inference,seconds=round_games(learner.model,az,frozen,history,streams,simulations=cfg.simulations,
                n_games=cfg.round_games,late=late,stop=lambda: bool(stop),
                progress=lambda positions,done,dt:pulse("self_play",f"{done}/{cfg.round_games} games, {positions/max(dt,.01):.2f} positions/s"))
            if stop:
                raise StopRound()
        except StopRound:
            streams=make_streams(cfg.seed,rng_before)
            emit("Interrupted self-play round discarded; restored its initial RNG streams")
            break
        old=stats["transitions"]
        count=sum(len(row["samples"]) for row in game_rows)
        updated=old+count
        updates,stats["credit"]=update_credit(old,updated,cfg.warmup,stats["credit"])
        stage="B" if late else "A"
        ply_counts=Counter()
        stage_identities=set()
        stage_trajectories=set()
        for i,row in enumerate(game_rows,1):
            samples=row.pop("samples")
            identities=row.pop("identities")
            stage_identities.update(identities)
            stage_trajectories.add(bytes(row["moves"]))
            for sample in samples:
                replay.add(sample)
            ply_counts.update(r["source"] for r in row["decisions"])
            row.update(version=stats["version"],stage=stage,game_index=stats["games"]+i,transitions=updated)
        stage_start=perf_counter()
        tick=stage_start
        learner.model.train()
        metrics=[]
        for i in range(updates):
            idx=streams["replay"].choice(len(replay.items),min(cfg.batch,len(replay.items)),replace=False)
            syms=streams["d4"].integers(8,size=len(idx))
            metrics.append(learner.update([transform(replay.items[j],int(sym)) for j,sym in zip(idx,syms,strict=True)]))
            now=perf_counter()
            if now-tick>=5:
                pulse("optimizer",f"{i+1}/{updates} updates this round")
                tick=now
        if updates and not all(torch.isfinite(p).all().item() for p in learner.model.parameters()):
            raise FloatingPointError("Optimizer produced nonfinite model parameters")
        fingerprints.update(stage_identities)
        trajectories.update(stage_trajectories)
        stats.update(games=stats["games"]+len(game_rows),transitions=updated,updates=learner.updates,
                     version=stats["version"]+bool(updates),rounds=stats["rounds"]+1,active_seconds=elapsed())
        fields=("td_loss","policy_loss","policy_batch_fraction","gradient_norm","q_min","q_max")
        diagnostics=dict(zip(fields,np.mean(metrics,axis=0).tolist() if metrics else [None]*len(fields)))
        if metrics:
            diagnostics.update(q_min=min(r[-2] for r in metrics),q_max=max(r[-1] for r in metrics))
        valid=sum(ply_counts[k] for k in ("search_evidence","immediate_win","unique_defense"))
        gpu_infer=sum(r["forward"] for r in inference.values()) if device.type=="cuda" else 0.
        transfers=sum(r["transfer"] for r in inference.values()) if device.type=="cuda" else 0.
        append(games_log,game_rows)
        append(rounds_log,[dict(**stats,**diagnostics,stage=stage,round_transitions=count,round_updates=updates,
            replay=len(replay.items),policy_evidence_fraction=valid/count,policy_sources=dict(ply_counts),
            simulations=sum(d["simulations"] for r in game_rows for d in r["decisions"]),
            families=dict(Counter(r["opening"]["family"] for r in game_rows)),
            opponents=dict(Counter(r["actual_opponent"] for r in game_rows)),
            outcomes=dict(Counter(r["winner"] for r in game_rows)),round_unique_games=len(stage_trajectories),
            unique_game_ratio=len(trajectories)/stats["games"],round_unique_states=len(stage_identities),
            canonical_state_ratio=len(fingerprints)/updated,selfplay_seconds=seconds,
            selfplay_cpu_seconds=max(0.,seconds-gpu_infer-transfers),selfplay_gpu_seconds=gpu_infer,
            inference_transfer_seconds=transfers,
            optimizer_seconds=perf_counter()-stage_start,inference=inference,
            gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)])
        pulse("round_committed",f"policy evidence {valid/count:.1%}")
        if elapsed()-stats["last_recovery"]>=cfg.recovery_seconds:
            stats["last_recovery"]=elapsed()
            checkpoint(SLOTS[slot])
            slot=1-slot
        if elapsed()-stats["last_archive"]>=cfg.archive_seconds:
            stats["last_archive"]=elapsed()
            name=f"transition_{stats['transitions']}"
            pool=(pool+[name])[-cfg.history_limit:]
            checkpoint(name)
            history={k:v for k,v in history.items() if k in pool}
            history[name]=historical_model(output/f"{name}.model.pt",device)
    checkpoint("latest")
    phase="stopped" if stop else "complete" if elapsed()>=limit else "round_limit"
    pulse(phase)
    return stats


class Tee:
    def __init__(self,console,file):
        self.console,self.file=console,file

    def write(self,text):
        self.console.write(text)
        self.file.write(text)
        self.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.file.flush()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--az-dir",type=Path,default=Path("tmp/exp004_phase5/enhanced_az/formal"))
    p.add_argument("--hours",type=float,default=8.)
    p.add_argument("--device",default="cuda")
    p.add_argument("--attempt",type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--rounds",type=int)
    args=p.parse_args()
    if not np.isfinite(args.hours) or args.hours<=0 or args.rounds is not None and args.rounds<1:
        p.error("Use positive training hours and round count")
    call=dict(smoke=args.smoke,round_limit=args.rounds)
    if args.attempt is None:
        train(args.output,args.az_dir,device_for(args.device),args.hours*3600,**call)
        return
    with (args.attempt/"stdout.log").open("a",encoding="utf-8") as out, (args.attempt/"stderr.log").open("a",encoding="utf-8") as err:
        with redirect_stdout(Tee(sys.stdout,out)),redirect_stderr(Tee(sys.stderr,err)):
            try:
                train(args.output,args.az_dir,device_for(args.device),args.hours*3600,**call)
            except Exception:
                import traceback
                traceback.print_exc()
                sys.exit(1)


if __name__=="__main__":
    main()
