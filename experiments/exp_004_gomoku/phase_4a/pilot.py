"""Run or resume the fixed-state pilot and six color-swapped games."""
import argparse
from collections import Counter
import csv
from itertools import combinations, product
import json
import logging
from pathlib import Path
import platform
import sqlite3
from time import perf_counter

import numpy as np

from ..core.board import Board, wins_at
from ..phase_2.benchmark import POSITIONS as ORIGINAL_POSITIONS
from .variants import VARIANTS, decide_variant

RESULTS = Path(__file__).parent / "results"
BUDGETS = (64, 256, 1024)
SEEDS = (404, 405, 406)
LATE_POSITION_SEED = 8404
MATCH_SEED = 5104
MATCH_BUDGET = 64


def positions():
    rng = np.random.default_rng(LATE_POSITION_SEED)
    # This full-board coloring has no five in any direction. Keep 80 of each color.
    colors = [[a for a in range(225) if ((a // 15 + 2 * (a % 15)) % 4 < 2) == black]
              for black in (True, False)]
    black_moves, white_moves = [rng.permutation(color)[:80] for color in colors]
    late = [int(a) for pair in zip(black_moves, white_moves, strict=True) for a in pair]
    original = {name: [15 * r + c for r, c in coords] for name, coords in ORIGINAL_POSITIONS.items()}
    return {**original, "empty": [], "edge_opening": [0, 16],
            "unique_block": [109, 110, 0, 111, 30, 112, 64, 113], "late": late}


def board_from_moves(moves):
    board = Board()
    for move in moves:
        board.make(move)
    if board.winner is not None:
        raise ValueError("Pilot opening must be nonterminal")
    return board


def tactical_labels(state):
    legal = state.legal_actions()
    wins = [a for a in legal if wins_at(state.cells, state.size, a, state.player)]
    threats = [a for a in legal if wins_at(state.cells, state.size, a, -state.player)]
    return wins, threats if not wins and len(threats) == 1 else []


def fixed_decision(name, moves, budget, seed, variant):
    state = board_from_moves(moves).snapshot()
    wins, blocks = tactical_labels(state)
    started = perf_counter()
    decision = decide_variant(variant, state, np.random.default_rng(seed), simulations=budget)
    seconds = perf_counter() - started
    diag = decision.diagnostics
    lengths = diag["rollout_length_distribution"]
    completed = diag["simulations"]
    assert completed == budget and decision.action in state.legal_actions()
    return dict(position=name, ply=len(moves), budget=budget, seed=seed, variant=variant,
                legal_count=len(state.legal_actions()), candidate_count=diag["candidate_count"],
                root_coverage=diag["root_coverage"], revisited_simulations=diag["revisited_simulations"],
                tree_depth_distribution=diag["tree_depth_distribution"], rollout_length_distribution=lengths,
                mean_rollout_length=sum(length * n for length, n in lengths.items()) / completed,
                simulations=completed, seconds=seconds, simulations_per_second=completed / seconds,
                action=decision.action, immediate_win_actions=wins, necessary_block_actions=blocks,
                immediate_win_hit=int(decision.action in wins) if wins else None,
                necessary_block_hit=int(decision.action in blocks) if blocks else None,
                root_visit_counts=diag["visits"], root_q_values=diag["q_values"])


def play_game(key, opening, black, white):
    board = board_from_moves(opening)
    moves = list(opening)
    timings = Counter()
    simulations = Counter()
    seats = {1: black, -1: white}
    while board.winner is None:
        ply = len(moves)
        rng = np.random.default_rng(np.random.SeedSequence(MATCH_SEED, spawn_key=(ply, int(board.player == -1))))
        variant = seats[board.player]
        decision = decide_variant(variant, board.snapshot(), rng, simulations=MATCH_BUDGET)
        diag = decision.diagnostics
        assert diag["simulations"] == MATCH_BUDGET
        timings[variant] += diag["seconds"]
        simulations[variant] += diag["simulations"]
        board.make(decision.action)
        moves.append(decision.action)
        if len(moves) % 8 == 0:
            logging.info("%s ply %d", key, len(moves))
    return dict(game=key, black=black, white=white, seed=MATCH_SEED, budget=MATCH_BUDGET,
                opening_plies=len(opening), plies=len(moves), winner=board.winner,
                winner_variant=seats.get(board.winner, "draw"), moves=moves,
                simulations=dict(simulations), search_seconds=dict(timings))


def run_units(db, kind, units, evaluate):
    saved = {key: json.loads(row) for key, row in db.execute("SELECT key, row FROM results WHERE kind=?", (kind,))}
    for i, (key, args) in enumerate(units, 1):
        if key not in saved:
            logging.info("%s %d/%d starting %s", kind, i, len(units), key)
            try:
                row = evaluate(*args)
                with db:
                    db.execute("INSERT INTO results VALUES (?, ?, ?)", (kind, key, json.dumps(row)))
                saved[key] = row
            except (Exception, KeyboardInterrupt):
                logging.exception("%s failed at %s", kind, key)
                raise
        logging.info("%s %d/%d recorded %s", kind, i, len(units), key)
    return [saved[key] for key, _ in units]


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":")) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("tmp/exp004_phase4a"))
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.work / "pilot.log", encoding="utf-8")])
    config = dict(schema=1, python=platform.python_version(), numpy=np.__version__,
                  platform=platform.platform(), board_size=15, variants=VARIANTS, positions=positions(),
                  position_seed=LATE_POSITION_SEED, seeds=SEEDS, budgets=BUDGETS,
                  exploration="sqrt(2)", gamma=1, rollout="uniform to terminal", fresh_tree=True,
                  time_limit=None, match=dict(opening="quiet", seed=MATCH_SEED, budget=MATCH_BUDGET,
                                             pairs=list(combinations(VARIANTS, 2))))
    fixed = [(f"{name}/{budget}/{seed}/{variant}", (name, config["positions"][name], budget, seed, variant))
             for name, budget, seed, variant in product(config["positions"], BUDGETS, SEEDS, VARIANTS)]
    games = [(f"{black}-{white}", (f"{black}-{white}", config["positions"]["quiet"], black, white))
             for pair in combinations(VARIANTS, 2) for black, white in (pair, pair[::-1])]
    db = sqlite3.connect(args.work / "checkpoint.sqlite3")
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
            encoded = json.dumps(config, sort_keys=True)
            previous = db.execute("SELECT value FROM config").fetchone()
            if previous is None:
                db.execute("INSERT INTO config VALUES (?)", (encoded,))
            elif previous[0] != encoded:
                raise ValueError("Checkpoint settings differ. Use a separate --work directory.")
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        write_csv(args.output / "pilot.csv", run_units(db, "fixed", fixed, fixed_decision))
        write_csv(args.output / "games.csv", run_units(db, "game", games, play_game))
    except (Exception, KeyboardInterrupt):
        logging.exception("Pilot stopped. Completed units remain in %s", args.work)
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
