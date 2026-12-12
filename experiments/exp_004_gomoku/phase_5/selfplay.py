"""Cross-game scheduling, trace targets, and disjoint RNG streams."""
from collections import deque
from time import perf_counter

import numpy as np

from ..core.board import Board
from ..learning.storage import Position
from .batched import BatchInference, puct_requests


def temperature_for_ply(ply):
    return ply < 20


def make_position(state, visits):
    target = np.zeros(state.size**2, dtype=np.float32)
    for a, n in visits.items():
        target[a] = n
    if target.sum() == 0:
        raise ValueError("A training target needs completed simulations")
    target /= target.sum()
    packed = (np.asarray(state.cells, np.int8) * state.player).tobytes()
    return packed, target.tobytes(), state.player


def play(opening, game_seed, search_seed, simul, *, max_plies=None, observer=None, beta=None):
    board = Board()
    moves = list(opening.moves)
    for a in moves:
        board.make(a)
    if board.winner is not None:
        raise ValueError("Self-play openings must be nonterminal")
    game_rng = np.random.default_rng(game_seed)
    search_rng = np.random.default_rng(search_seed)
    trace = []
    simulations = 0
    options = {} if beta is None else dict(enhanced=True, beta=beta)
    while board.winner is None and (max_plies is None or len(trace) < max_plies):
        state = board.snapshot()
        decision = yield from puct_requests(state, search_rng, simulations=simul, noise=True,
                                            action_rng=game_rng, temperature=temperature_for_ply(len(moves)), **options)
        simulations += decision.diagnostics["simulations"]
        trace.append(make_position(state, decision.diagnostics["visits"]) if beta is None else
                     (state, decision.diagnostics))
        moves.append(decision.action)
        board.make(decision.action)
        if observer:
            observer(board.winner is not None)
    examples = {}
    if beta is None:
        samples = ([Position(board_bytes, pi, board.reward(side)) for board_bytes, pi, side in trace]
                   if board.winner is not None else [])
    else:
        from .enhanced.targets import training_sample
        samples = [training_sample(state, d, board.winner) for state, d in trace] if board.winner is not None else []
        examples = dict(beta=beta, targets=[
            [s.source, s.policy_valid, "exact" if s.exact else "terminal", s.outcome, s.terminal_outcome,
             d["simulations"], d["candidate_count"], d["root_coverage"], d["internal_exact"],
             d["internal_singletons"], d["guidance_seconds"], d["guidance_tv"], d["noise_tv"]]
            for s, (_, d) in zip(samples, trace)
        ])
    return dict(samples=samples, moves=moves, game_seed=game_seed, search_seed=search_seed, winner=board.winner,
                positions=len(trace), simulations=simulations, opening=opening, **examples)


class StopRound(Exception):
    """The unfinished round is discarded and can be replayed from its saved RNG state."""


def run_round(model, openings, game_seeds, simulations, batch_size, *, search_seeds=None,
              stop=None, progress=None, max_plies=None, betas=None):
    inference = BatchInference(model)
    pending = deque()
    finished = [None] * len(openings)
    positions = terminals = 0
    started = perf_counter()

    def observe(ended):
        nonlocal positions, terminals
        positions += 1
        terminals += ended

    if search_seeds is None:
        search_seeds = [int(np.random.SeedSequence(seed, spawn_key=(1,)).generate_state(1)[0]) for seed in game_seeds]
    for index, (opening, seed, search_seed) in enumerate(zip(openings, game_seeds, search_seeds, strict=True)):
        worker = play(opening, seed, search_seed, simulations, max_plies=max_plies, observer=observe,
                      beta=None if betas is None else betas[index])
        try:
            pending.append((index, worker, next(worker)))
        except StopIteration as done:
            finished[index] = done.value
    tick = perf_counter()
    while pending:
        if stop and stop():
            for _, worker, _ in pending:
                worker.close()
            raise StopRound
        group = [pending.popleft() for _ in range(min(len(pending), batch_size))]
        result = inference([request for _, _, request in group])
        cpu_started = perf_counter()
        for (index, worker, _), evaluation in zip(group, result, strict=True):
            try:
                pending.append((index, worker, worker.send(evaluation)))
            except StopIteration as done:
                finished[index] = done.value
        inference.stats.bookkeeping += perf_counter() - cpu_started
        t = perf_counter()
        if progress and t - tick >= 5:
            progress(positions, terminals, t - started)
            tick = t
    return finished, inference.stats, perf_counter()-started
