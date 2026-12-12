"""Fixed tactical cases and color-swapped games with per-unit SQLite checkpoints."""
import argparse
from collections import Counter
from itertools import product
import json
import logging
from pathlib import Path
import platform
import sqlite3
from time import perf_counter

import numpy as np

from ..phase_2.search import Config, POLICIES
from ..phase_4a.pilot import BUDGETS, SEEDS, board_from_moves, run_units, write_csv
from ..phase_4b.pilot import replay
from .cases import positions, reference, reference_wins
from .schedule import OPENINGS, SCHEDULE, TIME_CAP
from .variants import VARIANTS, decide_variant

RESULTS = Path(__file__).parent / "results"
BASELINE_SHA = "293a8c7ba8b195fe1dafabe98514698d6e9a32bc"
EXTERNAL = ("Tactical", "Pattern Heuristic")
PATTERN_HIGH = ("quiet", "middle", "direct_win", "unique_block", "quiet_black_allows_fork",
                "quiet_white_allows_fork", "quiet_black_creates_fork")


def tactical_opportunities(action, wins, attacks):
    block = not wins and len(attacks) == 1
    multiple = not wins and len(attacks) >= 2
    return dict(win_opportunity=bool(wins), win_hit=bool(wins) and action in wins,
                block_opportunity=block, block_hit=block and action in attacks,
                multiple_threat=multiple, best_effort_hit=multiple and action in attacks)


def decision_stats(diag, elapsed, seconds):
    if diag is None:
        return dict(seconds=elapsed, simulations=None, simulations_per_second=None, exact=False,
                    reason=None, exact_value=None, timeout=False, fallback=False,
                    tree_depth=None, mean_rollout_length=None, rollout_calls=None, rollout_seconds=None,
                    in_tree_checks=None, filtered_nodes=None, candidate_edges_removed=None, exact_leaves=None,
                    board_terminal_leaves=None)
    n = diag["simulations"]
    depth, lengths = diag["tree_depth_distribution"], diag["rollout_length_distribution"]
    exact = diag.get("exact_tactical_decision", False)
    calls = diag["rollout_calls"]
    return dict(seconds=elapsed, simulations=n, simulations_per_second=n / elapsed, exact=exact,
                reason=diag.get("root_reason"), exact_value=diag.get("root_exact_value"),
                timeout=diag.get("timeout", seconds is not None and n < TIME_CAP),
                fallback=diag["fallback"], tree_depth=sum(d * count for d, count in depth.items()) / n if n else None,
                mean_rollout_length=sum(d * count for d, count in lengths.items()) / calls if calls else None,
                rollout_calls=calls, rollout_seconds=diag["rollout_seconds"],
                in_tree_checks=diag.get("in_tree_checks", 0),
                filtered_nodes=sum(diag.get("in_tree_filtered", {}).values()),
                candidate_edges_removed=diag.get("tree_candidate_reduction", 0),
                exact_leaves=sum(diag.get("exact_leaf_returns", {}).values()),
                board_terminal_leaves=diag.get("terminal_leaves", lengths.get(0, 0)))


def fixed_decision(name, moves, budget, seed, variant, seconds=None):
    state = board_from_moves(moves).snapshot()
    wins, attacks, blocks, loses, forks = reference(name, state)
    rng = np.random.default_rng(seed)
    started = perf_counter()
    decision = decide_variant(variant, state, rng, simulations=budget, seconds=seconds, profile=True)
    elapsed = perf_counter() - started
    diag = decision.diagnostics
    stats = decision_stats(diag, elapsed, seconds)
    if decision.action not in state.legal_actions() or (seconds is None and not stats["exact"] and
                                                        stats["simulations"] != budget):
        raise RuntimeError("Illegal action or incomplete fixed-budget search")
    visits, q = diag["visits"], diag["q_values"]
    keys = {a: (n, q[a]) for a, n in visits.items() if q[a] is not None}
    correct = {a: dict(visits=visits.get(a), q=q.get(a),
                       rank=(1 + sum(v > keys[a] for v in keys.values())) if a in keys else
                       (1 if stats["exact"] and a in visits else None)) for a in wins or blocks or forks}
    losing_q = {a: dict(visits=visits[a], q=q[a], error=q[a] + 1 if visits[a] else None)
                for a in loses if a in keys}
    return dict(position=name, variant=variant, budget=budget, time_limit=seconds, seed=seed, player=state.player,
                action=decision.action, **stats, **tactical_opportunities(decision.action, wins, attacks),
                candidate_count=diag["candidate_count"],
                root_candidates_before=diag.get("root_candidates_before", diag["candidate_count"]),
                root_coverage=diag["root_coverage"], tree_candidates_before=diag.get("tree_candidates_before", 0),
                in_tree_filtered=diag.get("in_tree_filtered", {}), exact_leaf_returns=diag.get("exact_leaf_returns", {}),
                depths=diag["tree_depth_distribution"], rollout_lengths=diag["rollout_length_distribution"],
                wins=list(wins), attacks=list(attacks), proven_loses=list(loses), proven_forks=list(forks),
                correct_stats=correct, losing_q=losing_q, visits=visits, q_values=q)


def play_game(key, opening, moves, black, white, budget, seconds, seed):
    board = board_from_moves(moves)
    trace = list(moves)
    decisions = []
    config = Config(seconds=None)
    seats = {1: black, -1: white}
    while board.winner is None:
        state = board.snapshot()
        ply = len(trace)
        variant = seats[state.player]
        wins, attacks = reference_wins(state)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(ply, int(state.player == -1))))
        started = perf_counter()
        if variant in VARIANTS:
            decision = decide_variant(variant, state, rng, simulations=budget, seconds=seconds, profile=True)
            elapsed = perf_counter() - started
            stats = decision_stats(decision.diagnostics, elapsed, seconds)
            if seconds is None and not stats["exact"] and stats["simulations"] != budget:
                raise RuntimeError(f"{variant} spent an unexpected number of simulations")
        else:
            decision = POLICIES[variant](state, state.legal_actions(), config, rng)
            stats = decision_stats(None, perf_counter() - started, seconds)
        board.make(decision.action)
        trace.append(decision.action)
        decisions.append(dict(game=key, opening=opening, budget=budget, time_limit=seconds, seed=seed, ply=ply,
                              player=state.player, variant=variant, opponent=seats[-state.player],
                              action=decision.action, **stats, **tactical_opportunities(decision.action, wins, attacks)))
        if len(decisions) % 6 == 0:
            logging.info("%s ply %d (%s, %.3fs)", key, len(trace), variant, stats["seconds"])
    if replay(trace) != board.winner:
        raise RuntimeError(f"Independent replay disagrees with game {key}")
    return dict(game=key, opening=opening, seed=seed, black=black, white=white, budget=budget,
                time_limit=seconds, winner=board.winner, winner_variant=seats.get(board.winner, "Draw"),
                opening_plies=len(moves), plies=len(trace), moves=trace, decisions=decisions)


def fixed_stage(db, config, output):
    openings = config["positions"]
    units = [(f"{n}/{b}/{s}/{v}", (n, openings[n], b, s, v))
             for b, n, s, v in product(BUDGETS, openings, SEEDS, VARIANTS)
             if not (v == "P2" and b == 1024 and n not in PATTERN_HIGH)]
    probes = [(f"probe/{n}/{t}/{v}", (n, openings[n], TIME_CAP, SEEDS[0], v, t))
              for n, t, v in product(("edge_opening", "unique_block"), (.5, 2.), ("C0", "C1", "C2"))]
    write_csv(output / "fixed.csv", run_units(db, "fixed", units, fixed_decision))
    write_csv(output / "timeout_probes.csv", run_units(db, "probe", probes, fixed_decision))


def matches_stage(db, config, output):
    games = []
    for opening, seed, simulations, seconds, pairs in config["schedule"]:
        lane = f"{seconds}s" if seconds is not None else f"{simulations}sim"
        for pair in pairs:
            for black, white in (pair, pair[::-1]):
                key = f"{lane}/{opening}/{seed}/{black}/{white}"
                games.append((key, (key, opening, config["openings"][opening], black, white,
                                    simulations, seconds, seed)))
    rows = run_units(db, "game", games, play_game)
    write_csv(output / "games.csv", [{k: v for k, v in row.items() if k != "decisions"} for row in rows])
    write_csv(output / "decisions.csv", [decision for row in rows for decision in row["decisions"]])
    counts = Counter()
    for row in rows:
        if replay(row["moves"]) != row["winner"]:
            raise ValueError(f"Stored outcome differs from replay: {row['game']}")
        for player, rival in ((row["black"], row["white"]), (row["white"], row["black"])):
            outcome = "D" if row["winner"] == 0 else "W" if row["winner_variant"] == player else "L"
            counts[row["opening"], row["budget"], row["time_limit"], player, rival, outcome] += 1
    keys = sorted({key[:-1] for key in counts}, key=str)
    write_csv(output / "wdl.csv", [dict(opening=k[0], budget=k[1], time_limit=k[2], variant=k[3], opponent=k[4],
                                        **{v: counts[(*k, v)] for v in "WDL"}) for k in keys])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fixed", "matches"))
    parser.add_argument("--work", type=Path, default=Path("tmp/exp004_phase4c"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.work / "pilot.log", encoding="utf-8")])
    config = dict(schema=1, baseline=BASELINE_SHA, python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), board_size=15, positions=positions(), variants=VARIANTS, seeds=SEEDS,
                  budgets=BUDGETS, pattern_1024_positions=PATTERN_HIGH, exploration="sqrt(2)", gamma=1,
                  candidate_mode="radius_2", final_selection="visits_then_q", fresh_tree=True, time_cap=TIME_CAP)
    if args.stage == "matches":
        config.update(openings=OPENINGS, schedule=SCHEDULE, external=EXTERNAL)
    db = sqlite3.connect(args.work / "checkpoint.sqlite3")
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS config (stage TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
            encoded = json.dumps(config, sort_keys=True)
            db.execute("INSERT OR IGNORE INTO config VALUES (?, ?)", (args.stage, encoded))
            if db.execute("SELECT value FROM config WHERE stage=?", (args.stage,)).fetchone()[0] != encoded:
                raise ValueError("Checkpoint settings differ. Use an independent --work directory.")
        (args.output / f"{args.stage}_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        runner = fixed_stage if args.stage == "fixed" else matches_stage
        runner(db, config, args.output)
    except (Exception, KeyboardInterrupt):
        logging.exception("Phase 4C %s interrupted; checkpoint at %s", args.stage, args.work)
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
