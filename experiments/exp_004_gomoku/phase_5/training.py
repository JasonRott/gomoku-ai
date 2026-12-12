"""Round-transactional global-context AlphaZero training."""
import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from ..learning.checkpoints import load_model, save, validate
from ..learning.neural import AZ_CONTEXT, device_for, planes
from ..learning.storage import Replay, augment
from ..phase_3.enhanced.runtime import SLOTS, Stop, archive_log, duration, emit, lock, newest, recovery_slot, verify
from .az import policy_loss
from .curriculum import INIT_SEED, select, stage
from .enhanced import experiment as enhanced_az
from .enhanced.targets import augment_sample, masked_policy_mean, policy_terms
from .profiling import GPUUtilization, initialize
from .selfplay import StopRound, run_round

DEFAULTS = dict(width=64, blocks=4, lr=1e-4, l2=1e-4, capacity=10000, warmup=2048,
                batch=256, replay_ratio=8, round_games=20, formal_budget=1000, seed=5506,
                simulations=128, inference_batch=20, pilot=True)
STREAMS = ("opening", "game", "search", "replay", "d4")


def rng_streams(seed, saved=None):
    result = {name: np.random.default_rng(child) for name, child in
              zip(STREAMS, np.random.SeedSequence(seed).spawn(len(STREAMS)), strict=True)}
    if saved is not None:
        for name, rng in result.items():
            rng.bit_generator.state = saved[name]
    return result


def rng_states(streams):
    return {name: rng.bit_generator.state for name, rng in streams.items()}


def credit(previous, added, warmup, ratio, batch, remainder):
    eligible = max(0, previous + added - max(previous, warmup))
    count, remain = divmod(remainder + ratio * eligible, batch)
    return count, remain, eligible


class Learner:
    def __init__(self, config, device):
        self.device = device
        self.config = config
        self.model = initialize(device, config.width, config.blocks)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)

    def update(self, samples):
        packed = np.stack([np.frombuffer(s.board, np.int8).reshape(15, 15) for s in samples])
        x = planes(packed, self.device)
        legal = ~(x[:, 0] + x[:, 1]).reshape(-1, 225).bool()
        pi = torch.as_tensor(np.stack([np.frombuffer(s.policy, np.float32) for s in samples]), device=self.device)
        z = torch.tensor([s.outcome for s in samples], dtype=torch.float32, device=self.device)
        logits, values = self.model(x)
        enhanced = getattr(self.config, "enhanced", False)
        if enhanced:
            mask = torch.tensor([s.policy_valid for s in samples], device=self.device)
            terms = policy_terms(logits, legal, pi)
            policy = masked_policy_mean(terms, mask)
        else:
            policy = policy_loss(logits, legal, pi)
        value = F.mse_loss(values, z)
        l2 = self.config.l2 * sum(p.square().sum() for p in self.model.parameters())
        self.optimizer.zero_grad(set_to_none=True)
        (policy + value + l2).backward()
        self.optimizer.step()
        losses = torch.stack((policy, value, l2)).detach().cpu().tolist()
        if not enhanced:
            return losses
        labeled = torch.stack((terms, (values-z).square())).detach().cpu().numpy().T
        groups = {}
        for sample, (ce, mse) in zip(samples, labeled, strict=True):
            row = groups.setdefault(sample.source, [0, 0, 0., 0.])
            row[0] += 1
            row[1] += sample.policy_valid
            row[2] += float(ce) if sample.policy_valid else 0.
            row[3] += float(mse)
        return losses, groups


def append_json(path, rows):
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def train(output, config, device, limit, *, stop=None, resume=False, pretrained=None):
    if limit < config.round_games or limit % config.round_games:
        raise ValueError("Cumulative game limit must be a positive multiple of a complete round")
    if not (config.batch <= config.warmup <= config.capacity and 1 <= config.inference_batch <= config.round_games):
        raise ValueError("Inconsistent replay or inference settings")
    output.mkdir(parents=True, exist_ok=True)
    stop = Stop(output / "STOP") if stop is None else stop
    with lock(output / ".training.lock"), stop.signals():
        return _train(output, config, device, limit, stop, resume, pretrained)


def _train(output, config, device, limit, stop, resume, pretrained=None):
    rounds_log = output / "training.jsonl"
    games_log = output / "games.jsonl"
    enhanced = getattr(config, "enhanced", False)
    mode = enhanced_az.MODE if enhanced else AZ_CONTEXT
    source = None
    if resume:
        source, _ = newest(output)
        if source is None:
            raise ValueError("No verified checkpoint for this run")
    elif any(output.glob("*.resume.pt")) or rounds_log.exists() or games_log.exists():
        raise ValueError("Existing run: use --resume or an independent output directory")

    learner = Learner(config, device)
    streams = rng_streams(config.seed)
    replay = Replay(config.capacity)
    stats = dict(games=0, transitions=0, updates=0, version=0, update_credit=0, eligible=0, evictions=0,
                 selfplay_seconds=0., update_seconds=0., active_seconds=0.)
    if source:
        full = torch.load(source, map_location="cpu", weights_only=False)
        validate(full["metadata"], "az")
        extension = full["extension"]
        if full["metadata"]["config"] != vars(config) or extension["mode"] != mode:
            raise ValueError("Resume requires the same Phase 5 configuration")
        learner.model.load_state_dict(full["model"])
        learner.optimizer.load_state_dict(full["optimizer"])
        torch.set_rng_state(full["cpu_rng"])
        if device.type == "cuda" and full["cuda_rng"]:
            torch.cuda.set_rng_state_all(full["cuda_rng"])
        streams = rng_streams(config.seed, extension["streams"])
        stats, replay = dict(full["metadata"]["stats"]), full["replay"]
        for path in (rounds_log, games_log):
            archive_log(path, stats["transitions"])
        emit(f"Resumed {source.name}: {stats['games']} games, {stats['transitions']} positions")
    elif enhanced:
        if pretrained is None:
            raise ValueError("Enhanced self-play requires the expert checkpoint")
        model, _ = load_model(pretrained, "az", device)
        learner.model.load_state_dict(model.state_dict())
        del model
        stats["simulations"] = 0
        emit(f"Loaded verified Expert Pretrained weights: {config.pretrained_sha}; fresh optimizer and empty replay")
    slot = recovery_slot(output, source)

    def checkpoint(name):
        started = perf_counter()
        save(output, name, "az", config, learner, replay, streams["game"], dict(stats),
             extension=dict(mode=mode, streams=rng_states(streams), stage="A" if config.pilot else
                            stage(stats["games"], config.formal_budget)))
        verify(output / f"{name}.json")
        emit(f"Saved {name} in {perf_counter()-started:.2f}s")

    if source is None:
        if not enhanced:
            emit(f"Independent init seed={INIT_SEED}, params={sum(p.numel() for p in learner.model.parameters()):,}")
        checkpoint("transition_0")
    excluded = enhanced_az.excluded_states() if enhanced else None
    initial_games, initial_seconds = stats["games"], stats["active_seconds"]
    while stats["games"] < limit and not stop:
        start = perf_counter()
        initial_states = rng_states(streams)
        stages = ["A" if config.pilot else stage(stats["games"] + i, config.formal_budget)
                  for i in range(config.round_games)]
        openings = ([select(streams["opening"], label, schedule=enhanced_az.SCHEDULE, excluded=excluded) for label in stages]
                    if enhanced else [select(streams["opening"], label) for label in stages])
        betas = [enhanced_az.guidance(stats["games"]+i) for i in range(config.round_games)] if enhanced else None
        game_seeds = [int(x) for x in streams["game"].integers(2**63, size=config.round_games)]
        search_seeds = [int(x) for x in streams["search"].integers(2**63, size=config.round_games)]
        learner.model.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        def progress(positions, finished, elapsed):
            segment_seconds = stats["active_seconds"]-initial_seconds
            committed_rate = (stats["games"]-initial_games)/segment_seconds if segment_seconds else None
            eta = duration((limit-stats["games"]-finished)/committed_rate if committed_rate else None)
            emit(f"Round {stats['games']//config.round_games+1}: {stats['games']}/{limit} committed, "
                 f"Stage {'/'.join(dict.fromkeys(stages))}, {stats['transitions']:,} positions, "
                 f"{stats['updates']:,} updates, {finished}/{config.round_games} round games, {positions:,} moves, "
                 f"{positions/elapsed:.1f} positions/s, ETA {eta}")

        try:
            with GPUUtilization(device.type == "cuda") as gpu:
                games, perf, elapsed = run_round(learner.model, openings, game_seeds, config.simulations,
                                                 config.inference_batch, search_seeds=search_seeds,
                                                 stop=lambda: bool(stop), progress=progress, betas=betas)
            if stop:
                raise StopRound
        except StopRound:
            streams = rng_streams(config.seed, initial_states)
            emit("Discarded partial round; its original RNG streams are restored")
            break
        added = sum(game["positions"] for game in games)
        end = stats["transitions"] + added
        version = stats["version"]
        count, stats["update_credit"], eligible = credit(stats["transitions"], added, config.warmup,
                                                         config.replay_ratio, config.batch, stats["update_credit"])
        stats["eligible"] += eligible
        rows, sequence = [], stats["transitions"]
        for i, (game, label) in enumerate(zip(games, stages, strict=True)):
            opening = game.pop("opening")
            for sample in game.pop("samples"):
                sequence += 1
                replay.add((sample, version, label, opening.family, sequence))
            rows.append(dict(**game, opening=asdict(opening), initial_ply=len(opening.moves), stage=label,
                             version=version, game_index=stats["games"]+i+1, transitions=end))
        stats["evictions"] = max(0, end - config.capacity)
        stats["transitions"] = end
        stats["games"] += config.round_games

        learner.model.train()
        update_start = perf_counter()
        losses, sampled_ages = [], []
        by_source = {}
        for _ in range(count):
            indices = streams["replay"].choice(len(replay.items), config.batch, replace=False)
            tags = [replay.items[i] for i in indices]
            syms = streams["d4"].integers(8, size=config.batch)
            transform = augment_sample if enhanced else augment
            result = learner.update([transform(tag[0], int(sym)) for tag, sym in zip(tags, syms, strict=True)])
            if enhanced:
                loss, groups = result
                for label, values in groups.items():
                    by_source[label] = np.asarray(by_source.get(label, [0, 0, 0, 0])) + values
                losses.append(loss)
            else:
                losses.append(result)
            sampled_ages.extend(end - tag[4] for tag in tags)
        update_seconds = perf_counter() - update_start
        stats["updates"] += count
        stats["version"] += bool(count)
        stats["selfplay_seconds"] += elapsed
        stats["update_seconds"] += update_seconds
        stats["active_seconds"] += perf_counter()-start
        ages = [end - tag[4] for tag in replay.items]
        distribution = lambda a: list(map(float, np.percentile(a, (0, 50, 90, 100)))) if a else None
        families = Counter(row["opening"]["family"] for row in rows)
        family_positions = Counter()
        for row in rows:
            family_positions[row["opening"]["family"]] += row["positions"]
        avg_losses = np.mean(losses, axis=0).tolist() if losses else [None]*3
        enhanced_detail = {}
        if enhanced:
            entries = [row for game in rows for row in game["targets"]]
            searched = [row for row in entries if row[5]]
            valid = sum(row[1] for row in entries)
            stats["simulations"] += sum(row["simulations"] for row in rows)
            enhanced_detail = dict(
                beta_min=min(betas), beta_max=max(betas), policy_valid=valid,
                target_sources=dict(Counter(row[0] for row in entries)),
                value_sources=dict(Counter(row[2] for row in entries)),
                internal_exact=sum(row[8] for row in entries), internal_singletons=sum(row[9] for row in entries),
                guidance_seconds=sum(row[10] for row in entries),
                mean_guidance_tv=float(np.mean([row[11] for row in searched])) if searched else None,
                mean_noise_tv=float(np.mean([row[12] for row in searched])) if searched else None,
                mean_candidates=float(np.mean([row[6] for row in searched])) if searched else None,
                mean_root_coverage=float(np.mean([row[7] for row in searched])) if searched else None,
                replay_target_sources=dict(Counter(tag[0].source for tag in replay.items)),
                losses_by_source={key: dict(n=int(n), n_policy=int(k), policy=float(ce/k) if k else None,
                                            value=float(mse/n)) for key, (n,k,ce,mse) in by_source.items()})
        detail = dict(**stats, added=added, round_updates=count, round_eligible=eligible, buffer=len(replay.items),
                      buffer_age_0_50_90_100=distribution(ages), sample_age_0_50_90_100=distribution(sampled_ages),
                      actual_ratio=stats["updates"]*config.batch/stats["eligible"] if stats["eligible"] else 0.,
                      round_ratio=count*config.batch/eligible if eligible else 0.,
                      policy_loss=avg_losses[0], value_loss=avg_losses[1], l2_loss=avg_losses[2],
                      initial_families=dict(families), family_positions=dict(family_positions),
                      replay_composition={key: dict(Counter(tag[index] for tag in replay.items))
                                          for key, index in (("version", 1), ("stage", 2), ("family", 3))},
                      mean_selfplay_plies=added / len(rows),
                      outcomes=dict(Counter(row["winner"] for row in rows)),
                      stages=dict(Counter(stages)), round_seconds=perf_counter()-start, round_selfplay_seconds=elapsed,
                      round_update_seconds=update_seconds,
                      simulations_per_s=sum(r["simulations"] for r in rows)/elapsed,
                      positions_per_s=added/elapsed, gpu_utilization=gpu.average,
                      peak_memory_mib=torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None,
                      inference=asdict(perf), **enhanced_detail)
        append_json(games_log, rows)
        append_json(rounds_log, [detail])
        emit(f"{stats['games']}/{limit} committed, {end:,} positions, +{count} updates "
             f"(total {stats['updates']}), policy/value/L2 {avg_losses}, buffer {len(replay.items)}")
        checkpoint(SLOTS[slot])
        slot = 1 - slot
        checkpoint(f"transition_{end}")
    checkpoint("latest")
    return stats


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, message):
        self.log.write(message)
        return self.console.write(message)

    def flush(self):
        self.log.flush()
        self.console.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--games", type=int, default=80)
    parser.add_argument("--simulations", type=int, choices=(64,128,256), default=128)
    parser.add_argument("--inference-batch", type=int, choices=(1,8,16,20), default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--formal-budget", type=int, default=1000)
    parser.add_argument("--formal", action="store_true", help="Use the full cumulative-game curriculum")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--enhanced", action="store_true")
    parser.add_argument("--pretrained", type=Path, help="Expert Pretrained weights-only checkpoint")
    args = parser.parse_args()
    config = SimpleNamespace(**(DEFAULTS | dict(simulations=args.simulations, inference_batch=args.inference_batch,
                                                formal_budget=args.formal_budget, pilot=not args.formal)))
    attempt = args.output / "attempts" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    attempt.mkdir(parents=True)
    with (attempt/"stdout.log").open("w", encoding="utf-8", buffering=1) as out, (
            attempt/"stderr.log").open("w", encoding="utf-8", buffering=1) as err, (
            redirect_stdout(Tee(sys.stdout, out))), redirect_stderr(Tee(sys.stderr, err)):
        try:
            torch.set_num_threads(2)
            if args.enhanced:
                if (args.pretrained is None or not args.pretrained.name.endswith(".model.pt")
                        or args.formal_budget != 4000 or args.games > 4000):
                    raise ValueError("Enhanced runs require --pretrained and --formal-budget 4000")
                document = verify(args.pretrained.with_name(args.pretrained.name.removesuffix(".model.pt")+".json"))
                if (document["metadata"].get("training_mode") != enhanced_az.MODE
                        or document["metadata"]["stats"]["updates"] != 500):
                    raise ValueError("Use the 500-update Enhanced Expert Pretrained checkpoint")
                config.enhanced = True
                config.seed = enhanced_az.PILOT_SEED if config.pilot else enhanced_az.FORMAL_SEED
                config.pretrained_sha = document["sha256"][args.pretrained.name]
            elif args.pretrained is not None:
                raise ValueError("--pretrained is only supported with --enhanced")
            print(vars(config), flush=True)
            train(args.output, config, device_for(args.device), args.games, resume=args.resume, pretrained=args.pretrained)
        except Exception:
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
