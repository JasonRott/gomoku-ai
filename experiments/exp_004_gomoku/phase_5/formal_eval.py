"""Resumable frozen evaluation for the formal Phase 5 milestones."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
import logging
from pathlib import Path
import platform
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ..core.board import Board
from ..learning.checkpoints import load_model
from ..learning.neural import AZ_CONTEXT, device_for
from ..phase_2.search import Config, POLICIES
from ..phase_3.enhanced.runtime import lock, verify
from ..phase_4a.pilot import run_units, write_csv
from ..phase_4b.pilot import replay
from ..phase_4c.variants import decide_variant
from .batched import BatchInference, puct_requests
from .curriculum import canonical, reconstruct
from .formal_cases import CASE_SEED, OPENING_SEEDS, complete_wins, fixed_cases, kind, openings
from .profiling import CASES, entropy

MILESTONES = (0, 100, 300, 600, 1000)
EXTENSION_MILESTONES = (1500, 2000, 3000, 4000)
EXTENSION_RIVALS = (0, 300, 1000, 2000, 3000)
BUDGETS = (64, 128, 256)
C2 = "C2 Tactical-filtered MCTS"
BASELINES = ("Random", "Tactical", "Pattern Heuristic", C2)


def get_checkpoints(run, milestones=MILESTONES):
    manifest_by_games = {}
    for path in sorted(run.glob("transition_*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["metadata"]["stats"]["games"] in milestones:
            manifest_by_games[document["metadata"]["stats"]["games"]] = (path, document)
    if set(manifest_by_games) != set(milestones):
        raise ValueError("Missing required checkpoints")
    result = {}
    for games in milestones:
        path, document = manifest_by_games[games]
        verify(path, document)
        metadata = document["metadata"]
        cfg = metadata["config"]
        if metadata["architecture"] != AZ_CONTEXT or cfg["pilot"] or cfg["formal_budget"] != 1000:
            raise ValueError(f"Not part of the formal track: {path}")
        result[games] = dict(stem=path.stem, metadata=metadata, sha256=document["sha256"])
    return result


def drive_requests(workers, inference, *, batch_limit=20, on_result=None, pulse=None):
    """Drive independent generators, keeping one request per generator in flight."""
    result = [None] * len(workers)
    pending = []
    started = perf_counter()
    heartbeat = started + 30
    evaluations = 0

    def completed(index, row):
        result[index] = row
        if on_result is not None:
            on_result(index, row)

    for i, worker in enumerate(workers):
        try:
            pending.append((i, worker, next(worker)))
        except StopIteration as done:
            completed(i, done.value)
    while pending:
        if pulse is not None:
            pulse()
        groups = defaultdict(list)
        for i, worker, (model, request) in pending:
            groups[model].append((i, worker, request))
        pending = []
        for model, group in groups.items():
            evaluations += len(group)
            for offset in range(0, len(group), batch_limit):
                window = group[offset:offset+batch_limit]
                outputs = inference[model]([r for _, _, r in window])
                for (i, worker, _), response in zip(window, outputs, strict=True):
                    try:
                        pending.append((i, worker, worker.send(response)))
                    except StopIteration as done:
                        completed(i, done.value)
        if on_result is not None and (now := perf_counter()) >= heartbeat:
            logging.info("Active paired games: %d, %d neural evaluations in %.1f s",
                         len(pending), evaluations, now-started)
            heartbeat = now + 30
    return result


def tagged(worker, model):
    try:
        request = next(worker)
    except StopIteration as done:
        return done.value
    while True:
        response = yield model, request
        try:
            request = worker.send(response)
        except StopIteration as done:
            return done.value


def fixed_cell(model, case, state, wins, threats, raw, value, budget, timing):
    legal = state.legal_actions()
    if not np.isfinite(raw).all() or (raw < 0).any() or not np.isclose(raw.sum(), 1):
        raise ValueError(f"Invalid masked prior at checkpoint {model} for {case}")
    seed = 7680
    raw_action = int(np.random.default_rng(seed).choice(np.array(legal)[raw == raw.max()]))
    priors = dict(zip(legal, map(float, raw), strict=True))
    label = kind(wins, threats)
    correct = wins or (threats if label == "block" else ())
    diagnostic_targets = wins or threats
    rng = np.random.default_rng(seed)
    result = yield from tagged(puct_requests(state, rng, simulations=budget, collect_metrics=True), model)
    d = result.diagnostics
    visits, q = d["visits"], d["q_values"]
    visited = sum(n > 0 for n in visits.values())
    counts = sorted(visits.values(), reverse=True)
    stats = {a: dict(prior=priors[a], prior_rank=1+int((raw > priors[a]).sum()),
                     visits=visits[a], visit_rank=1+sum(n > visits[a] for n in visits.values()),
                     search_rank=1+sum((visits[b], q[b]) > (visits[a], q[a]) for b in legal),
                     q=q[a]) for a in diagnostic_targets}
    return dict(checkpoint=model, case=case, budget=budget, timing=timing, side=state.player,
                legal=len(legal), kind=label, wins=list(wins), threats=list(threats), raw_action=raw_action,
                raw_hit=int(raw_action in correct) if correct else None, raw_value=value,
                action=result.action, search_hit=int(result.action in correct) if correct else None,
                raw_best_effort=int(raw_action in threats) if label == "multiple" else None,
                search_best_effort=int(result.action in threats) if label == "multiple" else None,
                prior_entropy=entropy(raw), visit_entropy=entropy(np.array(counts)/budget),
                root_coverage=visited/len(legal), revisits=budget-visited, top1_visits=counts[0],
                top5_visits=sum(counts[:5]), depths=d["tree_depth_distribution"],
                mean_depth=sum(k*v for k, v in d["tree_depth_distribution"].items())/budget,
                seconds=d["seconds"], visits=visits, correct=stats)


def fixed_group(inference, model, budget, definitions, labels, timing="batch"):
    names = (tuple(definitions) if timing == "batch" else tuple(CASES) if timing == "single"
             else ("unique_block", "white_horizontal_gap_block"))
    states = [reconstruct(definitions[name]) for name in names]
    predictions = []
    for start in range(0, len(states), 20):
        predictions.extend(inference[model]([(s, s.legal_actions()) for s in states[start:start+20]]))
    workers = [fixed_cell(model, name, state, *labels[name], *prediction, budget, timing)
               for name, state, prediction in zip(names, states, predictions, strict=True)]
    if timing == "single":
        return [drive_requests([worker], inference, batch_limit=1)[0] for worker in workers]
    return drive_requests(workers, inference)


def search_game(spec, inning):
    lane, checkpoint, opponent, opening, seed, swapped, mode = spec
    moves = list(inning)
    board = Board.from_snapshot(reconstruct(moves))
    model_name = f"{'Raw' if mode == 'raw' else 'AZ'}-{checkpoint}"
    black, white = (opponent, model_name) if swapped else (model_name, opponent)
    log = []
    while board.winner is None:
        state = board.snapshot()
        side = state.player
        policy = black if side == 1 else white
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(len(moves), int(side == -1))))
        started = perf_counter()
        exact = False
        sims = 0
        if policy.startswith("AZ-"):
            n = int(policy.removeprefix("AZ-"))
            decision = yield from tagged(puct_requests(state, rng, simulations=128), n)
            action = decision.action
            sims = decision.diagnostics["simulations"]
        elif policy.startswith("Raw-"):
            n = int(policy.removeprefix("Raw-"))
            legal = state.legal_actions()
            prior, _ = yield n, (state, legal)
            action = int(rng.choice(np.array(legal)[prior == prior.max()]))
        elif policy == C2:
            decision = decide_variant("C2", state, rng, simulations=128)
            action = decision.action
            sims = decision.diagnostics["simulations"]
            exact = decision.diagnostics["exact_tactical_decision"]
        else:
            action = POLICIES[policy](state, state.legal_actions(), Config(seconds=None), rng).action
        log.append(dict(ply=len(moves), side=side, policy=policy, action=action,
                        simulations=sims, exact=exact, seconds=perf_counter()-started))
        board.make(action)
        moves.append(action)
    if replay(moves) != board.winner:
        raise ValueError("Evaluation replay differs from terminal outcome")
    return dict(lane=lane, checkpoint=checkpoint, opponent=opponent, opening=opening, seed=seed, black=black,
                white=white, subject=model_name, initial_plies=len(inning), winner=board.winner,
                subject_reward=board.winner * (-1 if swapped else 1), moves=moves, decisions=log)


def match_group(inference, specs, definitions, *, on_result=None):
    return drive_requests([search_game(spec, definitions[spec[3]]) for spec in specs],
                          inference, on_result=on_result)


def evaluate_matches(db, inference, definitions, schedule, *, runner=match_group, storage="match"):
    total = sum(map(len, schedule))
    saved = {key: json.loads(row) for key, row in db.execute("SELECT key, row FROM results WHERE kind=?", (storage,))}
    logging.info("Paired games: %d/%d already recorded", len(saved), total)
    game_keys = []
    for group, specs in enumerate(schedule):
        keys = [f"{group}/{i}" for i in range(len(specs))]
        game_keys.extend(keys)
        pending = [(key, spec) for key, spec in zip(keys, specs, strict=True) if key not in saved]
        if not pending:
            continue

        def record(index, row):
            key, _ = pending[index]
            with db:
                db.execute("INSERT INTO results VALUES (?, ?, ?)", (storage, key, json.dumps(row)))
            saved[key] = row
            logging.info("Paired game %d/%d: %s vs %s, %s, seed %d, winner %d",
                         len(saved), total, row["black"], row["white"], row["opening"], row["seed"], row["winner"])

        logging.info("Paired game group %d/%d, %d remaining", group+1, len(schedule), len(pending))
        try:
            runner(inference, [spec for _, spec in pending], definitions, on_result=record)
        except (Exception, KeyboardInterrupt):
            logging.exception("Paired game group %d failed after %d of %d total games", group+1, len(saved), total)
            raise
    return [saved[key] for key in game_keys]


def holdout_game(opening, moves, black, white, seed):
    board = Board.from_snapshot(reconstruct(moves))
    trace = list(moves)
    while board.winner is None:
        state = board.snapshot()
        name = black if state.player == 1 else white
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(len(trace), int(state.player == -1))))
        action = POLICIES[name](state, state.legal_actions(), Config(seconds=None), rng).action
        board.make(action)
        trace.append(action)
    if replay(trace) != board.winner:
        raise ValueError("Holdout replay differs from terminal outcome")
    return dict(opening=opening, seed=seed, black=black, white=white, winner=board.winner,
                initial_plies=len(moves), moves=trace)


def phase_name(ply):
    return "early" if ply < 30 else "middle" if ply < 70 else "late"


def value_examples(holdouts, definitions, labels):
    examples = []
    for name, (wins, threats) in labels.items():
        if wins or len(threats) >= 2:
            state = reconstruct(definitions[name])
            examples.append(("exact_tactical", name, len(definitions[name]), state, 1 if wins else -1))
    for i, game in enumerate(holdouts):
        moves = game["moves"]
        board = Board()
        for ply, action in enumerate(moves):
            if ply >= game["initial_plies"] and ((ply-game["initial_plies"]) % 5 == 0 or ply == len(moves)-1):
                examples.append(("frozen_outcome", f"holdout_{i:02}", ply, board.snapshot(),
                                 game["winner"]*board.player))
            board.make(action)
    return examples


def value_group(inference, model, examples):
    rows = []
    for i in range(0, len(examples), 20):
        chunk = examples[i:i+20]
        predictions = inference[model]([(state, state.legal_actions()) for _, _, _, state, _ in chunk])
        for (source, name, ply, state, target), (_, estimate) in zip(chunk, predictions, strict=True):
            rows.append(dict(checkpoint=model, source=source, position=name, ply=ply, phase=phase_name(ply),
                             side=state.player, target=target, value=estimate, residual=estimate-target,
                             squared_error=(estimate-target)**2))
    return rows


def schedules(checkpoints=MILESTONES, direct_rivals=MILESTONES[:-1]):
    def make(lane, checkpoints, rivals, mode="search"):
        return [(lane, p, b, opening, seed, swap, mode) for p in checkpoints for b in rivals
                for opening, seed in OPENING_SEEDS.items() for swap in (False, True)]
    final = checkpoints[-1]
    return [make("external", [p], BASELINES) for p in checkpoints] + [
        make("direct", [final], [f"AZ-{p}" for p in direct_rivals]),
        make("raw", [final], ["Random", "Pattern Heuristic"], "raw"),
    ]


def verify_opening_isolation(run, definitions):
    with (run/"games.jsonl").open(encoding="utf-8") as stream:
        trained = {canonical(reconstruct(json.loads(line)["opening"]["moves"])) for line in stream}
    matches = [name for name, m in definitions.items() if m and canonical(reconstruct(m)) in trained]
    if matches:
        raise ValueError(f"Evaluation states present in curriculum under D4: {matches}")


def historical_results(history):
    names = ("fixed", "value", "games", "decisions", "holdout_games")
    paths = {name: history/f"{name}.csv" for name in names}
    saved = {}
    for name, path in paths.items():
        with path.open(encoding="utf-8", newline="") as stream:
            saved[name] = list(csv.DictReader(stream))
    config_path = history/"evaluation_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fingerprints = {}
    for path in (*paths.values(), config_path):
        with path.open("rb") as stream:
            fingerprints[path.name] = file_digest(stream, "sha256").hexdigest()
    return config, saved, fingerprints


def evaluate(run, output, device, *, history=None, base_run=None):
    milestones = EXTENSION_MILESTONES if history is not None else MILESTONES
    schedule = schedules(milestones, EXTENSION_RIVALS) if history is not None else schedules()
    checkpoints = get_checkpoints(run, milestones)
    definitions = fixed_cases()
    starts = openings()
    holdout_starts = starts | {"holdout_middle": definitions["late"][:50], "holdout_late": definitions["late"]}
    holdout_seeds = dict(OPENING_SEEDS, holdout_middle=7613, holdout_late=7614)
    labels = {name: complete_wins(reconstruct(moves)) for name, moves in definitions.items()}
    verify_opening_isolation(run, definitions | holdout_starts)
    models = {p: BatchInference(load_model(run/f"{c['stem']}.model.pt", "az", device)[0])
              for p, c in checkpoints.items()}
    config = dict(checkpoints=checkpoints, case_seed=CASE_SEED, definitions=definitions, openings=starts,
                  labels=labels, schedules=schedule, holdout_openings=holdout_starts,
                  holdout_seeds=holdout_seeds, noise=False, temperature=False,
                  runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                               cuda=torch.version.cuda, device=str(device), gpu=torch.cuda.get_device_name(device)))
    saved = defaultdict(list)
    if history is not None:
        previous_config, saved, fingerprints = historical_results(history)
        for key in ("case_seed", "definitions", "openings", "labels", "holdout_openings",
                    "holdout_seeds", "noise", "temperature"):
            if json.dumps(config[key], sort_keys=True) != json.dumps(previous_config[key], sort_keys=True):
                raise ValueError(f"Historical evaluation conditions differ: {key}")
        historical_checkpoints = get_checkpoints(base_run)
        if {str(p): c for p, c in historical_checkpoints.items()} != previous_config["checkpoints"]:
            raise ValueError("Historical checkpoint hashes or metadata do not match the reference evaluation")
        for p in EXTENSION_RIVALS:
            if p in historical_checkpoints:
                stem = historical_checkpoints[p]["stem"]
                models[p] = BatchInference(load_model(base_run/f"{stem}.model.pt", "az", device)[0])
        config.update(checkpoints=historical_checkpoints | checkpoints,
                      schedules=previous_config["schedules"]+schedule,
                      historical_runtime=previous_config["runtime"], historical_inputs_sha256=fingerprints,
                      evaluated_checkpoints=milestones, reused_checkpoints=MILESTONES)
    with sqlite3.connect(output/"checkpoint.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        previous = db.execute("SELECT value FROM config").fetchone()
        record = json.dumps(config, sort_keys=True)
        if previous and previous[0] != record:
            raise ValueError("Evaluation checkpoint has different inputs")
        if not previous:
            db.execute("INSERT INTO config VALUES (?)", (record,))
        db.commit()
        (output/"evaluation_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
        final = milestones[-1]
        fixed = [(f"{p}/{b}/batch", (models, p, b, definitions, labels)) for p in milestones for b in BUDGETS]
        fixed.extend((f"{final}/{b}/single", (models, final, b, definitions, labels, "single")) for b in BUDGETS)
        fixed.append((f"{final}/1024/representative", (models, final, 1024, definitions, labels, "representative")))
        write_csv(output/"fixed.csv", saved["fixed"]+[r for group in run_units(db, "fixed", fixed, fixed_group) for r in group])
        if history is None:
            holdouts = [(f"{n}/{a}/{b}", (n, holdout_starts[n], a, b, seed+200))
                        for n, seed in holdout_seeds.items()
                        for pair in (("Random", "Pattern Heuristic"), ("Tactical", "Pattern Heuristic"))
                        for a, b in (pair, pair[::-1])]
            holdout = run_units(db, "holdout", holdouts, holdout_game)
            write_csv(output/"holdout_games.csv", holdout)
        else:
            holdout = [dict(r, moves=json.loads(r["moves"]), initial_plies=int(r["initial_plies"]), winner=int(r["winner"]))
                       for r in saved["holdout_games"]]
            write_csv(output/"holdout_games.csv", saved["holdout_games"])
        examples = value_examples(holdout, definitions, labels)
        value_jobs = [(str(p), (models, p, examples)) for p in milestones]
        write_csv(output/"value.csv", saved["value"]+[r for group in run_units(db, "value", value_jobs, value_group) for r in group])
        rows = evaluate_matches(db, models, starts, schedule)
        games, decisions = saved["games"], saved["decisions"]
        for i, row in enumerate(rows, len(games)):
            row = dict(row)
            moves = row.pop("decisions")
            games.append(dict(game=i, **row))
            decisions.extend(dict(game=i, lane=row["lane"], opening=row["opening"], **move) for move in moves)
        write_csv(output/"games.csv", games)
        write_csv(output/"decisions.csv", decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history", type=Path, help="Published 1,000-game results to reuse")
    parser.add_argument("--base-run", type=Path, help="Original 1,000-game run with frozen weights")
    args = parser.parse_args()
    if bool(args.history) != bool(args.base_run) or (args.history and args.history.resolve() == args.output.resolve()):
        parser.error("Supply --history and --base-run together and use a separate output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.output/"evaluation.log", encoding="utf-8")])
    torch.set_num_threads(2)
    with lock(args.output/".evaluation.lock"):
        evaluate(args.run, args.output, device_for("cuda"), history=args.history, base_run=args.base_run)


if __name__ == "__main__":
    main()
