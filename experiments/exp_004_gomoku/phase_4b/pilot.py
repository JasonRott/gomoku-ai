"""Run/resume the Phase 4B fixed-position and color-swapped evaluations."""
import argparse
from collections import Counter
import cProfile
from functools import cache
from itertools import product
import json
import logging
from pathlib import Path
import platform
import pstats
import sqlite3
from time import perf_counter

import numpy as np

from ..core.board import full_scan
from ..phase_2.search import POLICIES, Config
from ..phase_4a.pilot import BUDGETS, SEEDS, board_from_moves, positions as prior_positions, run_units, write_csv
from .rollouts import TEMPERATURE
from .schedule import EXTERNAL, SCHEDULE, TIME_CAP
from .variants import ROLLOUTS, decide_rollout

RESULTS = Path(__file__).parent / "results"
BASELINE_SHA = "ccdb71ae74b8cf18ac5f71c66224eb59083e9478"
MATCH_SEEDS = {"quiet": 5904, "middle": 5905}


def interleave(black, white):
    return [15 * r + c for i in range(len(black)) for r, c in
            ([black[i], white[i]] if i < len(white) else [black[i]])]


def positions():
    return {
        **prior_positions(),
        "white_diagonal_gap_win": interleave([(0,14),(14,0),(12,13),(8,1),(10,4)],
                                              [(2,2),(3,3),(5,5),(6,6)]),
        "white_boundary_vertical_block": interleave([(0,13),(1,13),(2,13),(3,13)],
                                                     [(14,0),(8,1),(10,4)]),
        "black_antidiagonal_win_vs_threat": interleave([(2,12),(3,11),(4,10),(5,9)],
                                                        [(12,0),(12,1),(12,2),(12,3)]),
        "white_horizontal_gap_block": interleave([(8,5),(8,6),(8,8),(8,9)],
                                                   [(14,0),(12,4),(10,4)]),
        "black_multiple_threats": interleave([(1,1),(3,12),(8,0),(14,14)],
                                              [(5,4),(5,5),(5,6),(5,7)]),
    }


@cache
def tactical_labels(state):
    """Independent five-window reference, isolated from the search policy."""
    cells = list(state.cells)
    wins, threats = [], []
    for action in state.legal_actions():
        for side, labels in ((state.player, wins), (-state.player, threats)):
            cells[action] = side
            if full_scan(cells, state.size) == side:
                labels.append(action)
        cells[action] = 0
    return wins, threats, threats if not wins and len(threats) == 1 else []


def decision_stats(diag, elapsed, seconds):
    completed = diag["simulations"]
    lengths = diag["rollout_length_distribution"]
    plies = sum(length * count for length, count in lengths.items())
    return dict(seconds=elapsed, simulations=completed, simulations_per_second=completed / elapsed,
                rollout_plies=plies, mean_rollout_length=plies / completed if completed else None,
                rollout_calls=diag["rollout_calls"], rollout_seconds=diag["rollout_seconds"],
                interrupted_rollout_seconds=diag["interrupted_rollout_seconds"],
                rollout_seconds_per_ply=diag["rollout_seconds"] / plies if plies else None,
                rollout_seconds_per_simulation=diag["rollout_seconds"] / completed if completed else None,
                seconds_per_simulation=elapsed / completed if completed else None,
                timeout=seconds is not None and completed < TIME_CAP,
                cap_limited=seconds is not None and completed == TIME_CAP,
                fallback=diag["fallback"])


def fixed_decision(name, moves, budget, seed, variant, seconds=None):
    state = board_from_moves(moves).snapshot()
    wins, threats, blocks = tactical_labels(state)
    rng = np.random.default_rng(seed)
    start = perf_counter()
    decision = decide_rollout(variant, state, rng, simulations=budget, seconds=seconds, profile=True)
    elapsed = perf_counter() - start
    diag = decision.diagnostics
    assert decision.action in state.legal_actions() and (seconds is not None or diag["simulations"] == budget)
    visits, q = diag["visits"], diag["q_values"]
    correct = {a: dict(visits=visits[a], q=q[a], rank=1 + sum((n, q[b]) > (visits[a], q[a])
                                                           for b, n in visits.items()))
               for a in wins or blocks}
    return dict(position=name, ply=len(moves), player=state.player, variant=variant, seed=seed,
                budget=budget, time_limit=seconds, **decision_stats(diag, elapsed, seconds),
                candidate_count=diag["candidate_count"], root_coverage=diag["root_coverage"],
                tree_depth_distribution=diag["tree_depth_distribution"],
                rollout_length_distribution=diag["rollout_length_distribution"],
                action=decision.action, win_actions=wins, opponent_win_actions=threats,
                necessary_block_actions=blocks, correct_action_stats=correct,
                win_hit=int(decision.action in wins) if wins else None,
                block_hit=int(decision.action in blocks) if blocks else None,
                visits=visits, q_values=q)


def profile_decision(name, moves, variant):
    state = board_from_moves(moves).snapshot()
    profile = cProfile.Profile()
    profile.runcall(decide_rollout, variant, state, np.random.default_rng(SEEDS[0]), simulations=64)
    stats = pstats.Stats(profile)
    top = sorted(stats.stats.items(), key=lambda item: item[1][2], reverse=True)[:20]
    return dict(position=name, variant=variant, simulations=64, seed=SEEDS[0], profile_seconds=stats.total_tt,
                functions=[dict(module=Path(file).name, function=func, calls=calls, self_seconds=own,
                                cumulative_seconds=cumulative)
                           for (file, _, func), (_, calls, own, cumulative, _) in top])


def replay(moves):
    """Independently apply alternating stones and scan each state for a terminal result."""
    cells = [0] * 225
    winner = None
    player = 1
    for action in moves:
        if winner is not None or type(action) is not int or not 0 <= action < len(cells) or cells[action]:
            raise ValueError(f"Invalid replay move {action}")
        cells[action] = player
        winner = full_scan(cells, 15)
        player = -player
    if winner is None:
        raise ValueError("Replay did not reach a terminal state")
    return winner


def play_game(key, opening, moves, black, white, budget, seconds, seed):
    board = board_from_moves(moves)
    trace = list(moves)
    config = Config(seconds=None)
    seats = {1: black, -1: white}
    decisions = []
    while board.winner is None:
        ply = len(trace)
        state = board.snapshot()
        variant = seats[state.player]
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(ply, int(state.player == -1))))
        started = perf_counter()
        if variant in ROLLOUTS:
            decision = decide_rollout(variant, state, rng, simulations=budget, seconds=seconds, profile=True)
            metrics = decision_stats(decision.diagnostics, perf_counter() - started, seconds)
            if seconds is None and metrics["simulations"] != budget:
                raise RuntimeError(f"{variant} did not exhaust its simulation budget")
        else:
            decision = POLICIES[variant](state, state.legal_actions(), config, rng)
            metrics = dict(seconds=perf_counter() - started, simulations=None, simulations_per_second=None,
                           rollout_plies=None, mean_rollout_length=None, rollout_calls=None, rollout_seconds=None,
                           interrupted_rollout_seconds=None, rollout_seconds_per_ply=None,
                           rollout_seconds_per_simulation=None, seconds_per_simulation=None,
                           timeout=False, cap_limited=False, fallback=decision.diagnostics.get("fallback", False))
        board.make(decision.action)
        trace.append(decision.action)
        decisions.append(dict(game=key, opening=opening, budget=budget, time_limit=seconds, seed=seed,
                              ply=ply, player=state.player, variant=variant, action=decision.action, **metrics))
        if len(decisions) % 4 == 0:
            logging.info("%s ply %d (%s, %.3fs)", key, len(trace), variant, metrics["seconds"])
    if replay(trace) != board.winner:
        raise RuntimeError(f"Independent replay disagrees with game {key}")
    return dict(game=key, opening=opening, seed=seed, black=black, white=white, budget=budget,
                time_limit=seconds, winner=board.winner, winner_variant=seats.get(board.winner, "Draw"),
                opening_plies=len(moves), plies=len(trace), moves=trace, decisions=decisions)


def config_for(stage):
    config = dict(schema=1, baseline=BASELINE_SHA, python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), board_size=15, positions=positions(), variants=list(ROLLOUTS),
                  seeds=SEEDS, temperature=TEMPERATURE, exploration="sqrt(2)", gamma=1,
                  candidate_mode="radius_2", final_selection="visits_then_q", fresh_tree=True)
    if stage == "profile":
        config.update(budgets=BUDGETS, timeout_probes=(.5, 2.), timeout_cap=TIME_CAP,
                      profile_positions=("quiet", "edge_opening", "late"))
    return config


def profile_stage(db, config, output):
    openings = config["positions"]
    fixed = [(f"{n}/{b}/{s}/{v}", (n, openings[n], b, s, v))
             for b, n, s, v in product(BUDGETS, openings, SEEDS, ROLLOUTS)]
    probes = [(f"probe/{t}/{v}", ("edge_opening", openings["edge_opening"], TIME_CAP, SEEDS[0], v, t))
              for t, v in product(config["timeout_probes"], ROLLOUTS)]
    profiler = [(f"{n}/{v}", (n, openings[n], v)) for n, v in product(config["profile_positions"], ROLLOUTS)]
    write_csv(output / "fixed.csv", run_units(db, "fixed", fixed, fixed_decision))
    write_csv(output / "timeout_probes.csv", run_units(db, "probe", probes, fixed_decision))
    rows = run_units(db, "profile", profiler, profile_decision)
    write_csv(output / "profiling.csv", [
        {**{k: v for k, v in row.items() if k != "functions"}, **func}
        for row in rows for func in row["functions"]])


def matches_stage(db, config, output):
    games = []
    for schedule in config["schedule"]:
        opening, budget, time_limit, pairs = (schedule[key] for key in ("opening", "budget", "seconds", "pairs"))
        for pair in pairs:
            for black, white in (pair, pair[::-1]):
                lane = f"{time_limit}s" if time_limit is not None else f"{budget}sim"
                key = f"{lane}/{opening}/{black}/{white}"
                games.append((key, (key, opening, config["positions"][opening], black, white,
                                    budget, time_limit, config["match_seeds"][opening])))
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
    groups = sorted({key[:-1] for key in counts}, key=str)
    write_csv(output / "wdl.csv", [dict(opening=key[0], budget=key[1], time_limit=key[2], variant=key[3],
                                        opponent=key[4], **{v: counts[(*key, v)] for v in "WDL"}) for key in groups])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "matches"))
    parser.add_argument("--work", type=Path, default=Path("tmp/exp004_phase4b"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.work / "pilot.log", encoding="utf-8")])
    config = config_for(args.stage)
    if args.stage == "matches":
        config.update(schedule=SCHEDULE, match_seeds=MATCH_SEEDS, external=EXTERNAL)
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
        runner = profile_stage if args.stage == "profile" else matches_stage
        runner(db, config, args.output)
    except (Exception, KeyboardInterrupt):
        logging.exception("Phase 4B %s interrupted; checkpoint at %s", args.stage, args.work)
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
