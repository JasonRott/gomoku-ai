"""Run a locked, resumable frozen tournament with serial batch-one decisions."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import logging
from pathlib import Path
import platform
import sqlite3
from time import perf_counter

import numpy as np

from ..core.board import Board
from ..phase_3.enhanced.runtime import lock
from ..phase_4a.pilot import run_units, write_csv
from ..phase_5.curriculum import reconstruct
from ..phase_5.formal_audit import Trace
from ..phase_7b.cases import key as canonical, reserve
from ..phase_7b.experiment import read, write
from .registry import (Budget, DEPTH_LIMIT, PHASE, REFERENCE, ROOT, RULES, SIMULATION_LIMIT,
                       STRATEGIES, artifacts, decide, evaluator, verified, _load)

SEED = 724921
COHORTS = {"Fast": .1, "Standard": 1., "Strong": 5., "Extended": 30., "Fixed512": None}
REPRESENTATIVES = ("random","tactical","pattern","ab","ddqn-original",REFERENCE,"uct","c2",
                   "az-original-pure","az-2400-enhanced","neural-ab-p","initial-p0",
                   "t31701-p0","latest-tactical","latest-p0")
SHORTLIST = ("latest-p0", "t31701-p0", "latest-tactical", "initial-p0",
             "az-2400-enhanced", "ab", "c2", "neural-ab-p")


class RunBudgetReached(RuntimeError):
    """Resume after a run-level time cap has been reached."""


class Deadline:
    def __init__(self, until):
        self.until = until

    def is_set(self):
        return perf_counter() >= self.until


def make_openings():
    history = read(PHASE / "phase_7b/results/setup.json")
    excluded = reserve(ROOT / "tmp/exp004_phase7/formal")
    excluded.update(canonical(row["moves"]) for row in (*history["starts"].values(), *history["cases"].values()))
    fixed = read(PHASE / "phase_5/results/search_effectiveness/cases.json")["cases"]
    excluded.update(canonical(row["moves"]) for row in fixed.values())
    rng = np.random.default_rng(SEED)
    result = [{"name": "empty", "family": "Empty", "moves": [], "seed": SEED}]
    for i in range(27):
        family = ("Concentrated", "Distributed", "Middle")[i % 3]
        for _ in range(1000):
            count = int(rng.integers(16, 25) if family == "Middle" else rng.integers(6, 13))
            if family == "Concentrated":
                x, y = map(int, rng.integers(3, 12, 2))
                pool = [15 * a + b for a in range(x - 3, x + 4) for b in range(y - 3, y + 4)]
            else:
                pool = np.arange(225)
            moves = list(map(int, rng.choice(pool, count, replace=False)))
            identity = canonical(moves)
            if identity in excluded:
                continue
            trace = Trace()
            try:
                for move in moves:
                    trace.place(move)
            except ValueError:
                continue
            if trace.winner is None and not any(trace.targets.values()):
                excluded.add(identity)
                result.append(dict(name=f"{family.lower()}-{i:02}", family=family, moves=moves, seed=SEED + i + 1))
                break
        else:
            raise ValueError("Unable to draw a quiet opening")
    return result


def play(black, white, opening, cohort, device, *, cancel=None, alternate=None):
    default = Budget(seconds=COHORTS.get(cohort), simulations=512 if cohort == "Fixed512" else None)
    budgets = alternate or (default, default)
    return continue_game(black, white, opening, budgets, device, cancel=cancel, cohort=cohort)


def continue_game(black, white, opening, budgets, device, *, cancel=None, cohort="Interactive", external=None,
                  progress=None):
    moves = list(opening["moves"])
    board = Board.from_snapshot(reconstruct(moves))
    seat_rng = tuple(np.random.default_rng(stream) for stream in np.random.SeedSequence(opening["seed"]).spawn(2))
    decisions = []
    trees = {}
    binding = object()
    start = perf_counter()
    while board.winner is None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Batch cancelled")
        side = int(board.player == -1)
        policy = (black, white)[side]
        native = STRATEGIES.get(policy)
        budget = budgets[side]
        snapshot = board.snapshot()
        before = perf_counter()
        if progress is not None:
            progress(policy,budget,before)
        if native and native.method == "r2" and side not in trees:
            from ..phase_5.batched import SearchSession
            trees[side] = SearchSession(snapshot,binding,evaluator=evaluator(policy,device,budget.prior_temperature),
                                        discount=True)
        if native:
            try:
                d = decide(policy, snapshot, budget, seat_rng[side], device=device, cancelled=cancel,
                           session=trees.get(side), binding=binding,moves=moves)
            except Exception:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Batch cancelled") from None
                raise
        elif external:
            d = external.choose(snapshot,budget.seconds)
        else:
            raise ValueError(f"Unknown policy {policy}")
        if cancel is not None and cancel.is_set():
            raise InterruptedError("Batch cancelled")
        elapsed = perf_counter() - before
        s = d.diagnostics
        searched = native is None or native.searches
        time_limit = budget.seconds if searched else None
        simulations = s.get("simulations")
        nodes = s.get("nodes")
        depth = s.get("completed_depth", max(s.get("tree_depth_distribution", {}), default=0))
        direct = bool(s.get("exact_tactical_decision"))
        if direct:
            reason = s.get("root_reason") or s.get("root_tactic")
        elif s.get("early_stop"):
            reason = s.get("proof_source") or "solved"
        elif time_limit is not None and elapsed >= time_limit:
            reason = "deadline"
        elif simulations is not None and simulations == (budget.simulations or SIMULATION_LIMIT):
            reason = "simulations"
        elif budget.nodes is not None and nodes == budget.nodes:
            reason = "nodes"
        elif searched and nodes is not None:
            reason = "depth" if depth == (budget.depth or DEPTH_LIMIT) else "search-returned"
        else:
            reason = "native" if not searched else "search-returned"
        decisions.append(dict(ply=len(moves), side=board.player, policy=policy, action=int(d.action),
                              seconds=elapsed, deadline=time_limit,
                              overrun=max(0, elapsed-time_limit) if time_limit is not None else None,
                              simulations=simulations, nodes=nodes, depth=depth, direct=direct,
                              stop=reason, fallback=bool(s.get("fallback")),
                              neural_evals=s.get("inference_calls", int("inference_seconds" in s and nodes is None)),
                              neural_seconds=s.get("inference_seconds"), budget=asdict(budget),
                              engine_diagnostics=s.get("engine_diagnostics")))
        if cohort=="Interactive" and native:
            from .registry import identity
            decisions[-1].update(strategy_identity=identity(policy,budget,device),diagnostics=s)
        board.make(d.action)
        for tree in trees.values():
            tree.advance(d.action,board.snapshot())
        moves.append(int(d.action))
    trajectory = sha256(bytes(moves)).hexdigest()
    result = dict(black=black, white=white, winner=board.winner, moves=moves, initial_plies=len(opening["moves"]),
                  opening=opening["name"], seed=opening["seed"], family=opening["family"], trajectory=trajectory,
                  cohort=cohort, seconds=perf_counter()-start, decisions=decisions)
    audit(result)
    return result


def audit(game):
    trace = Trace()
    opening, moves = game["initial_plies"], game["moves"]
    for action in moves[:opening]:
        trace.place(action)
    for action, row in zip(moves[opening:], game["decisions"], strict=True):
        side = trace.side
        policy = game["black"] if side == 1 else game["white"]
        assert (row["ply"], row["side"], row["policy"], row["action"]) == (trace.ply, side, policy, action)
        if row["direct"]:
            label, hit = trace.tactical(action)
            assert label in {"win", "block", "multiple"} and hit and not row["fallback"]
        spec = row["budget"]
        if spec["simulations"] is not None and row["simulations"] is not None:
            assert row["simulations"] <= spec["simulations"]
        if spec["nodes"] is not None and row["nodes"] is not None:
            assert row["nodes"] <= spec["nodes"]
        if row["deadline"] is not None:
            assert row["overrun"] == max(0., row["seconds"] - row["deadline"])
        trace.place(action)
    assert trace.winner == game["winner"] and sha256(bytes(moves)).hexdigest() == game["trajectory"]


def paired(p1, p2, openings, cohort):
    return [(cohort, name, b, w) for name in openings for b, w in ((p1, p2), (p2, p1))]


def pilot_schedule(openings):
    name = openings[1]["name"]
    return (paired("t31701-p0", REFERENCE, [name], "Fast") +
            paired("latest-p0", "ab", [name], "Standard") +
            paired("t31701-p0", "ab", [name], "PilotStrong10") +
            paired("latest-p0", "az-2400-enhanced", [name], "Extended"))


def screening_schedule(openings, available):
    representatives = [key for key in REPRESENTATIVES if key in available and key != REFERENCE]
    names = [row["name"] for row in openings]
    return [game for cohort in ("Fast", "Standard", "Strong") for i, policy in enumerate(representatives)
            for game in paired(policy, REFERENCE, [names[i % 4], names[(i+2) % 4]], cohort)]


def finals_schedule(openings, available, screening):
    from .ratings import fit

    names = [row["name"] for row in openings]
    ratings = fit([r for r in screening if r["cohort"] == "Strong"], REFERENCE)
    candidates = sorted((s for s in ratings if s != REFERENCE), key=ratings.get, reverse=True)
    # Anchor-only screening often ties on ceiling. Prefer previously supported contenders within a tie.
    contenders = sorted(candidates, key=lambda s: (-round(ratings[s], 5),
                       SHORTLIST.index(s) if s in SHORTLIST else len(SHORTLIST), s))[:4]
    strong = []
    for left, right in combinations(contenders, 2):
        # Confirm the closest top pairing with 20 openings. Every other pair gets a
        # seat-swapped game before its ranking is shown with an uncertainty band.
        important = (contenders.index(left),contenders.index(right)) == (0,1)
        sample = names[4:24] if important else [names[4+(contenders.index(left)+contenders.index(right))%4]]
        strong.extend(paired(left, right, sample, "Strong"))
    sim_strategies = [s for s in ("initial-p0", "t31701-p0", "latest-p0", "az-2400-enhanced", "c2") if s in available]
    fixed = [game for policy in sim_strategies for game in paired(policy, REFERENCE, names[4:8], "Fixed512")]
    return strong + fixed


def extended_schedule(openings, strong):
    from .ratings import fit

    ratings = fit([r for r in strong if r["cohort"] == "Strong"], REFERENCE)
    top = [s for s in sorted(ratings, key=ratings.get, reverse=True) if s != REFERENCE][:2]
    names = [openings[24]["name"]]
    return [game for left, right in ((top[0],REFERENCE),(top[1],REFERENCE))
            for game in paired(left, right, names, "Extended")]


def prepare(work, device):
    import torch

    torch.set_num_threads(1)
    path = work / "config.json"
    candidates = {}
    for name, (file, sha, kind, arch, source) in artifacts().items():
        error = None
        try:
            _load(*verified(name), device)
        except (ValueError, OSError, RuntimeError) as exc:
            error = str(exc)
        candidates[name] = dict(path=str(file.relative_to(ROOT).as_posix()), sha256=sha, kind=kind,
                                architecture=arch, source=source, available=error is None, error=error)
        logging.info("Model %s verified=%s", name, error is None)
    if not candidates[REFERENCE]["available"]:
        raise ValueError("The Enhanced DDQN 1M Elo anchor is unavailable")
    config = dict(seed=SEED, rules=RULES, device=device, batch=1, platform=platform.platform(), torch=str(torch.__version__),
                  hardware=torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                  simulation_guard=SIMULATION_LIMIT, maximum_legal_depth=DEPTH_LIMIT, archive_reuse=False,
                  # Keep the historical tournament manifest's strategy schema for existing runs.
                  presets=COHORTS, models=candidates,
                  strategies={key:dict(label=v.label,method=v.method,artifact=v.artifact,representative=v.representative)
                              for key,v in STRATEGIES.items() if v.backend is None})
    if path.exists():
        saved = read(path)
        if {k:v for k,v in saved.items() if k != "openings"} != config:
            raise ValueError("Run provenance changed. Use a new output directory.")
        return saved
    config["openings"] = make_openings()
    write(path, config)
    return config


def run_plan(db, work, storage, schedule, cfg, device, deadline=float("inf")):
    path = work / f"{storage}_schedule.json"
    encoded = [list(item) for item in schedule]
    if path.exists() and read(path) != encoded:
        raise ValueError(f"Cannot resume a changed {storage} schedule")
    write(path, encoded)
    openings = {r["name"]:r for r in cfg["openings"]}
    jobs = [(f"{cohort}/{name}/{b}/{w}", (b,w,openings[name],cohort,device)) for cohort,name,b,w in schedule]
    def run_game(*args):
        stop = Deadline(deadline)
        if stop.is_set():
            raise RunBudgetReached("Run ceiling reached. All prior games remain recoverable.")
        alternate = None
        if args[3] == "PilotStrong10":
            alternate = (Budget(seconds=10.),)*2
        try:
            return play(*args,alternate=alternate,cancel=stop)
        except InterruptedError as exc:
            if stop.is_set():
                raise RunBudgetReached("Run ceiling reached. All prior games remain recoverable.") from exc
            raise

    result = run_units(db, storage, jobs, run_game)
    seen = set()
    for (cohort, name, black, white), row in zip(schedule, result, strict=True):
        assert (row["cohort"],row["opening"],row["black"],row["white"]) == (cohort,name,black,white)
        assert (cohort,name,black,white) not in seen
        seen.add((cohort,name,black,white))
        assert row["moves"][:row["initial_plies"]] == openings[name]["moves"] and row["seed"] == openings[name]["seed"]
        audit(row)
    return result


def export(work, rows, *, pilot=False):
    suffix = "_pilot" if pilot else ""
    games, decisions = [], []
    for index, row in enumerate(rows, 1):
        games.append(dict(game=index, **{k:v for k,v in row.items() if k != "decisions"}))
        decisions.extend(dict(game=index, **r) for r in row["decisions"])
    write_csv(work / f"games{suffix}.csv", games)
    write_csv(work / f"decisions{suffix}.csv", decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--stage", choices=("pilot", "screen", "main", "all"), default="pilot")
    parser.add_argument("--skip-pilot", action="store_true", help="Use when a separate cost qualification has already run.")
    parser.add_argument("--wall-hours", type=float, default=3)
    args = parser.parse_args()
    if not np.isfinite(args.wall_hours) or args.wall_hours <= 0:
        parser.error("--wall-hours must be finite and positive")
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = perf_counter()
    deadline = start + args.wall_hours*3600
    with lock(args.output / "owner.lock"), sqlite3.connect(args.output / "tournament.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        cfg = prepare(args.output, args.device)
        available = {k for k,v in STRATEGIES.items() if v.artifact is None or cfg["models"][v.artifact]["available"]}
        if not args.skip_pilot:
            pilot = run_plan(db,args.output,"pilot",pilot_schedule(cfg["openings"]),cfg,args.device,deadline)
            export(args.output,pilot,pilot=True)
        if args.stage == "pilot":
            return
        rows = run_plan(db,args.output,"screen",screening_schedule(cfg["openings"],available),cfg,args.device,deadline)
        export(args.output,rows)
        if args.stage in ("main","all"):
            final = run_plan(db,args.output,"finals",finals_schedule(cfg["openings"],available,rows),cfg,args.device,deadline)
            rows += final
            export(args.output,rows)
            write(args.output/"completion.json",dict(stage="main",games=len(rows),wall_seconds=perf_counter()-start))
        if args.stage == "all":
            rows += run_plan(db,args.output,"extended",extended_schedule(cfg["openings"],rows),cfg,args.device,deadline)
            export(args.output,rows)
        write(args.output/"completion.json", dict(stage=args.stage, games=len(rows), wall_seconds=perf_counter()-start))


if __name__ == "__main__":
    main()
