"""Small frozen-checkpoint evaluation with exchanged colors."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..learning.checkpoints import load_model
from ..learning.neural import device_for
from ..phase_2.search import Config, POLICIES
from ..phase_4a.pilot import board_from_moves
from ..phase_4b.pilot import replay
from ..phase_4c.cases import positions, reference_wins
from ..phase_4c.variants import decide_variant
from .batched import BatchInference, puct_requests
from .profiling import search_rows, write_csv

PILOT = "Pilot PUCT"
INITIAL = "Initial PUCT"
MATCHUPS = (("Random", "quiet"), ("Tactical", "middle"), ("Pattern Heuristic", "quiet"),
            ("Tactical-filtered MCTS", "middle"), (INITIAL, "middle"))


def match(opening_name, opening, black, white, seed, budget):
    board = board_from_moves(opening)
    moves = list(opening)
    seats = {1: black, -1: white}
    tactical = defaultdict(lambda: dict(wins=0, win_hit=0, blocks=0, block_hit=0))
    while board.winner is None:
        state = board.snapshot()
        name = seats[state.player]
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(len(moves), int(state.player == -1))))
        wins, threats = reference_wins(state)
        if name in (PILOT, INITIAL):
            worker = puct_requests(state, rng, simulations=budget)
            request = next(worker)
            while True:
                evaluated = yield name, request
                try:
                    request = worker.send(evaluated)
                except StopIteration as done:
                    decision = done.value
                    break
        elif name == "Tactical-filtered MCTS":
            decision = decide_variant("C2", state, rng, simulations=budget)
        else:
            decision = POLICIES[name](state, state.legal_actions(), Config(seconds=None), rng)
        count = tactical[name]
        if wins:
            count["wins"] += 1
            count["win_hit"] += decision.action in wins
        elif len(threats) == 1:
            count["blocks"] += 1
            count["block_hit"] += decision.action in threats
        board.make(decision.action)
        moves.append(decision.action)
    if replay(moves) != board.winner:
        raise RuntimeError("Independent replay disagreed with the match outcome")
    return dict(opening=opening_name, opening_plies=len(opening), black=black, white=white, seed=seed,
                budget=budget, winner=board.winner, winner_policy=seats.get(board.winner, "Draw"),
                plies=len(moves), moves=json.dumps(moves), tactics=json.dumps(tactical))


def play_matches(initial, pilot, budget):
    openings = positions()
    inference = {PILOT: BatchInference(pilot), INITIAL: BatchInference(initial)}
    pending = []
    for i, (opponent, opening) in enumerate(MATCHUPS):
        for black, white in ((PILOT, opponent), (opponent, PILOT)):
            worker = match(opening, openings[opening], black, white, 5550+i, budget)
            pending.append((worker, next(worker)))
    finished = 0
    start = perf_counter()
    while pending:
        grouped = defaultdict(list)
        for worker, (name, request) in pending:
            grouped[name].append((worker, request))
        pending = []
        for name, entries in grouped.items():
            values = inference[name]([req for _, req in entries])
            for (worker, _), value in zip(entries, values, strict=True):
                try:
                    pending.append((worker, worker.send(value)))
                except StopIteration as done:
                    finished += 1
                    print(f"Evaluation {finished}/10 · {done.value['winner_policy']} · "
                          f"{done.value['plies']} plies · {perf_counter()-start:.1f}s", flush=True)
                    yield done.value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--simulations", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = device_for(args.device)
    initial, _ = load_model(args.run / "transition_0.model.pt", "az", device)
    pilot, _ = load_model(args.run / "latest.model.pt", "az", device)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "frozen_search.csv", [*search_rows(initial, "initial"), *search_rows(pilot, "pilot")])
    write_csv(args.output / "games.csv", list(play_matches(initial, pilot, args.simulations)))


if __name__ == "__main__":
    main()
