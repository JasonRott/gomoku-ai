"""Frozen Raw, Pure PUCT and Enhanced PUCT comparisons on the original evaluation set."""
import argparse
from functools import partial
from hashlib import file_digest
import json
import logging
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import torch

from ...core.board import Board
from ...learning.checkpoints import load_model
from ...learning.neural import device_for
from ...phase_2.search import Config, POLICIES
from ...phase_3.ddqn import policy as ddqn_policy
from ...phase_3.enhanced.runtime import lock, verify
from ...phase_4a.pilot import run_units, write_csv
from ...phase_4b.pilot import replay
from ...phase_4c.variants import decide_variant
from ..batched import BatchInference, puct_requests
from ..curriculum import reconstruct
from ..formal_audit import Trace, read_jsonl
from ..formal_eval import (BASELINES, C2, drive_requests, evaluate_matches, get_checkpoints,
                           historical_results, tagged, value_examples, value_group)
from ..profiling import entropy
from .experiment import MODE, RESULTS, TEACHER, TEACHER_SHA

MILESTONES = (0,100,300,600,1000,1200,2000,2400,3000,4000)
MATCHES = (0,1000,2400,4000)
TIME_SECONDS = .25


def checkpoints(run, expert):
    records = {}
    for folder, paths in ((run, sorted(run.glob("transition_*.json"))),
                          (expert, [expert/"random_init.json", expert/"pretrained.json"])):
        for path in paths:
            doc = json.loads(path.read_text(encoding="utf-8"))
            label = ("init" if path.stem == "random_init" else doc["metadata"]["stats"]["games"])
            if folder == run and (label == 0 or label not in MILESTONES):
                continue
            if doc["metadata"].get("training_mode") != MODE or label in records:
                raise ValueError(f"Incompatible or duplicate Enhanced checkpoint: {path}")
            verify(path, doc)
            records[label] = (folder/f"{path.stem}.model.pt", doc)
    if set(records) != set(MILESTONES) | {"init"}:
        raise ValueError("Missing Enhanced milestones")
    return records


def fixed_worker(model, name, state, labels, raw, value, budget, mode):
    legal = state.legal_actions()
    winners, attacks = labels
    correct = winners or (attacks if len(attacks) == 1 else [])
    kind = "win" if winners else "block" if len(attacks) == 1 else "multiple" if attacks else "quiet"
    rng = np.random.default_rng(7680)
    raw_action = int(rng.choice(np.asarray(legal)[raw == raw.max()]))
    chosen = raw_action
    d = {}
    if mode != "raw":
        result = yield from tagged(puct_requests(state, np.random.default_rng(7680), simulations=budget,
                                                 collect_metrics=True, enhanced=mode=="enhanced"), model)
        chosen, d = result.action, result.diagnostics
    simulations = d.get("simulations", 0)
    visits, q = d.get("visits", {}), d.get("q_values", {})
    priors = dict(zip(legal, map(float, raw), strict=True))
    targets = {}
    for a in winners or attacks:
        targets[a] = dict(prior=priors[a], prior_rank=1+int((raw > priors[a]).sum()),
                          visits=visits.get(a), q=q.get(a), selected=a == chosen,
                          search_rank=1+sum((visits[b],q[b]) > (visits[a],q[a]) for b in visits) if a in visits else None)
    return dict(checkpoint=model, case=name, mode=mode, budget=budget, kind=kind, color=state.player,
                action=chosen, raw_action=raw_action, correct=int(chosen in correct) if correct else None,
                best_effort=int(chosen in attacks) if kind=="multiple" else None, value=value,
                prior_entropy=entropy(raw), simulations=simulations,
                candidates=d.get("candidate_count", len(legal)), inference_calls=d.get("inference_calls", int(mode=="raw")),
                prior_top_probability=float(raw.max()), root_tactic=d.get("root_tactic"), fallback=d.get("fallback",False),
                visit_entropy=entropy(np.array(list(visits.values()))/simulations) if simulations else None,
                root_coverage=sum(n>0 for n in visits.values())/len(visits) if simulations else None,
                depth=sum(k*v for k,v in d["tree_depth_distribution"].items())/simulations if simulations else None,
                internal_exact=d.get("internal_exact",0), internal_singletons=d.get("internal_singletons",0),
                seconds=d.get("seconds"), targets=targets)


def fixed_group(models, checkpoint, mode, budget, definitions, labels):
    states = [reconstruct(moves) for moves in definitions.values()]
    predictions = []
    for i in range(0, len(states), 20):
        predictions.extend(models[checkpoint]([(s, s.legal_actions()) for s in states[i:i+20]]))
    workers = [fixed_worker(checkpoint, name, state, labels[name], *prediction, budget, mode)
               for name, state, prediction in zip(definitions, states, predictions, strict=True)]
    return drive_requests(workers, models)


def match_schedule(seeds):
    def pairs(lane, checkpoint, opponents, mode, names):
        return [(lane, checkpoint, rival, name, seeds[name], swap, mode)
                for rival in opponents for name in names for swap in (False,True)]
    rivals = (*BASELINES, "O-1000", "O-4000", "DDQN")
    names = tuple(seeds)
    runs = [pairs("sim", p, rivals, "E", names) for p in MATCHES]
    runs += [pairs("sim", 4000, ("Random", "Pattern Heuristic", "O-4000"), mode, names[:2])
             for mode in ("R","P")]
    time = [pairs("time", 4000, (rival,), "E", names[:2]) for rival in ("O-4000", C2)]
    return runs, time


def game_worker(spec, prefix, teacher):
    lane, checkpoint, rival, opening, seed, swapped, mode = spec
    subject = f"{mode}-{checkpoint}"
    black, white = (rival,subject) if swapped else (subject,rival)
    board = Board.from_snapshot(reconstruct(prefix))
    moves = list(prefix)
    decisions = []
    seconds = TIME_SECONDS if lane == "time" else None
    budget = 4096 if seconds else 128
    while board.winner is None:
        state = board.snapshot()
        side = state.player
        policy = black if side == 1 else white
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(len(moves),int(side == -1))))
        started = perf_counter()
        d = {}
        if policy.startswith(("E-", "P-", "O-", "R-")):
            kind, point = policy.split("-")
            model = policy if kind == "O" else int(point)
            if kind == "R":
                legal = state.legal_actions()
                priors, _ = yield model, (state, legal)
                action = int(rng.choice(np.asarray(legal)[priors==priors.max()]))
            else:
                result = yield from tagged(puct_requests(state, rng, simulations=budget, seconds=seconds,
                                                         enhanced=kind=="E"), model)
                action, d = result.action, result.diagnostics
        elif policy == C2:
            result = decide_variant("C2", state, rng, simulations=budget, seconds=seconds)
            action, d = result.action, result.diagnostics
        elif policy == "DDQN":
            action = ddqn_policy(teacher, state, state.legal_actions(), rng).action
        else:
            action = POLICIES[policy](state, state.legal_actions(), Config(seconds=None), rng).action
        elapsed = perf_counter()-started
        decisions.append(dict(ply=len(moves), side=side, policy=policy, action=action, seconds=elapsed,
                              simulations=d.get("simulations",0), exact=bool(d.get("exact_tactical_decision")),
                              root_tactic=d.get("root_tactic", d.get("root_reason")), fallback=bool(d.get("fallback")),
                              requested_simulations=budget if policy.startswith(("E-","P-","O-")) or policy==C2 else 0))
        board.make(action)
        moves.append(action)
    if replay(moves) != board.winner:
        raise ValueError("Independent game replay does not agree with the engine")
    return dict(lane=lane, checkpoint=checkpoint, subject=subject, opponent=rival, opening=opening, seed=seed,
                black=black, white=white, initial_plies=len(prefix), winner=board.winner,
                subject_reward=board.winner*(-1 if swapped else 1), moves=moves, decisions=decisions)


def matches(inference, specs, starts, *, teacher, on_result, serial=False):
    workers = [game_worker(spec, starts[spec[3]], teacher) for spec in specs]
    if not serial:
        return drive_requests(workers, inference, on_result=on_result)
    completed = []
    for i, worker in enumerate(workers):
        row, = drive_requests([worker], inference, batch_limit=1)
        on_result(i, row)
        completed.append(row)
    return completed


def color_baseline(run, examples):
    counts = {1: [], -1: []}
    # Fit two constants to actual terminal outcomes from Enhanced self-play. No evaluation labels enter the fit.
    for game in read_jsonl(run/"games.jsonl")[-1000:]:
        for ply in range(game["initial_ply"], len(game["moves"])):
            side = 1 if ply % 2 == 0 else -1
            counts[side].append(side*game["winner"])
    prediction = {side: float(np.mean(labels)) for side,labels in counts.items()}
    rows = []
    from ..formal_eval import phase_name
    for source, name, ply, state, target in examples:
        value = prediction[state.player]
        rows.append(dict(checkpoint="color_only", source=source, position=name, ply=ply, phase=phase_name(ply),
                         side=state.player, target=target, value=value, residual=value-target, squared_error=(value-target)**2))
    return rows, prediction


def evaluate(args, device):
    records = checkpoints(args.run, args.expert)
    reference, saved, fingerprints = historical_results(RESULTS/"formal_1000")
    historical = {}
    models = {key: BatchInference(load_model(path, "az", device)[0]) for key, (path, _) in records.items()}
    for count in (1000,4000):
        root = args.original_1000 if count == 1000 else args.original_4000
        doc = get_checkpoints(root, (count,))[count]
        models[f"O-{count}"] = BatchInference(load_model(root/f"{doc['stem']}.model.pt", "az", device)[0])
        historical[count] = doc
    checked = verify(TEACHER.with_name(TEACHER.name.removesuffix(".model.pt")+".json"))
    if checked["sha256"][TEACHER.name] != TEACHER_SHA:
        raise ValueError("Unexpected Enhanced DDQN model in the paired evaluation")
    teacher, teacher_meta = load_model(TEACHER, "ddqn", device)
    definitions, starts, labels = (reference[key] for key in ("definitions","openings","labels"))
    seeds = {name: reference["holdout_seeds"][name] for name in starts}
    sim_plan, time_plan = match_schedule(seeds)
    holdouts = [dict(r, moves=json.loads(r["moves"]), initial_plies=int(r["initial_plies"]), winner=int(r["winner"]))
                for r in saved["holdout_games"]]
    examples = value_examples(holdouts, definitions, labels)
    color_rows, color_values = color_baseline(args.run, examples)
    original_fixed = RESULTS/"formal_4000/fixed.csv"
    with original_fixed.open("rb") as stream:
        fingerprints["formal_4000/fixed.csv"] = file_digest(stream,"sha256").hexdigest()
    config = dict(checkpoints={str(k): doc for k, (_,doc) in records.items()}, original=historical,
                  teacher=teacher_meta, definitions=definitions, labels=labels, openings=starts,
                  seeds=seeds, reference_sha256=fingerprints, sim_plan=sim_plan, time_plan=time_plan,
                  time_seconds=TIME_SECONDS, color_baseline=color_values,
                  color_fit="Actual Enhanced terminal outcomes, positions generated in games 3001–4000",
                  noise=False, temperature_sampling=False, pattern_guidance=False)
    with sqlite3.connect(args.output/"evaluation.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        record = json.dumps(config, sort_keys=False)
        previous = db.execute("SELECT value FROM config").fetchone()
        if previous and json.loads(previous[0]) != json.loads(record):
            raise ValueError("Evaluation inputs differ from the saved run")
        if not previous:
            db.execute("INSERT INTO config VALUES (?)", (record,))
        db.commit()
        (args.output/"evaluation_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
        keys = ("init", *MILESTONES)
        fixed = [(f"{p}/{mode}/{budget}", (models, p, mode, budget, definitions, labels))
                 for p in keys for mode,budget in (("raw",0),("pure",128),("enhanced",128))]
        fixed.extend((f"{p}/{mode}/{budget}", (models,p,mode,budget,definitions,labels))
                     for p in (0,4000) for mode in ("pure","enhanced") for budget in (64,256))
        write_csv(args.output/"fixed.csv", [r for g in run_units(db,"fixed",fixed,fixed_group) for r in g])
        values = [(str(p), (models, p, examples)) for p in keys]
        write_csv(args.output/"value.csv", [r for g in run_units(db,"value",values,value_group) for r in g]+color_rows)
        (args.output/"original_fixed.csv").write_bytes(original_fixed.read_bytes())
        write_csv(args.output/"original_holdout_games.csv", saved["holdout_games"])
        played = evaluate_matches(db, models, starts, sim_plan, runner=partial(matches, teacher=teacher))
        played += evaluate_matches(db, models, starts, time_plan, runner=partial(matches,teacher=teacher,serial=True),
                                   storage="timed_match")
        rows, decisions = [], []
        for i, game in enumerate(played,1):
            row = dict(game)
            row["game"] = i
            moves = row.pop("decisions")
            trace = Trace()
            for a in row["moves"][:row["initial_plies"]]:
                trace.place(a)
            for a, d in zip(row["moves"][row["initial_plies"]:],moves,strict=True):
                kind, hit = trace.tactical(a)
                if d["action"] != a or d["side"] != trace.side:
                    raise ValueError("Evaluation decision trace diverged")
                trace.place(a)
                decisions.append(dict(game=i,lane=row["lane"],**d,opportunity=kind,tactical_hit=hit))
            if trace.winner != row["winner"]:
                raise ValueError("Independent decision replay disagrees")
            rows.append(row)
        write_csv(args.output/"games.csv", rows)
        write_csv(args.output/"decisions.csv", decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","expert","output","original-1000","original-4000"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(args.output/"evaluation.log", encoding="utf-8")])
    with lock(args.output/".evaluation.lock"):
        evaluate(args, device_for("cuda"))


if __name__ == "__main__":
    main()
