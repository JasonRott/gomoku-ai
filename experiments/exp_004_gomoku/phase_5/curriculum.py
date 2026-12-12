"""Seeded legal prefixes. Only the starting board reaches the learner."""
from dataclasses import dataclass
from functools import cache

import numpy as np

from ..core.board import Board, DIRECTIONS
from ..core.symmetry import mappings
from ..phase_2.search import Config, POLICIES
from ..phase_4c.cases import positions, reference_wins
INIT_SEED = 5504
FAMILIES = ("Empty", "General", "Tactical")
SCHEDULE = {"A": (.30, .40, .30), "B": (.60, .30, .10), "C": (1., 0., 0.)}
MOTIFS = {
    "attack_three": ((0, 1, 2), True),
    "attack_gap_three": ((0, 1, 3), True),
    "defend_three": ((0, 1, 2), False),
    "defend_gap_four": ((0, 1, 3, 4), False),
    "attack_four": ((0, 1, 2, 3), True),
}


@dataclass(frozen=True)
class Opening:
    family: str
    source: str
    seed: int
    moves: tuple[int, ...]


def stage(games, formal_budget):
    if games * 10 < formal_budget * 3:
        return "A"
    if games * 10 < formal_budget * 6:
        return "B"
    return "C"


def reconstruct(moves):
    board = Board()
    for move in moves:
        board.make(move)
    if board.winner is not None:
        raise ValueError("Curriculum prefix must be nonterminal")
    return board.snapshot()


def canonical(state):
    cells = state.cells
    return state.player, min(tuple(cells[i] for i in mapping) for mapping in mappings(state.size))


@cache
def held_out_keys():
    return {canonical(reconstruct(moves)) for moves in positions().values() if moves}


def general(seed, rng):
    policy = str(rng.choice(("Random", "Tactical", "Pattern Heuristic")))
    board, moves = Board(), []
    limit = int(rng.integers(8, 25))
    config = Config(seconds=None)
    for _ in range(limit):
        state = board.snapshot()
        action = POLICIES[policy](state, state.legal_actions(), config, rng).action
        board.make(action)
        if board.winner is not None:
            break
        moves.append(action)
    return Opening("General", policy, seed, tuple(moves))


def tactical(seed, rng):
    motif = str(rng.choice(tuple(MOTIFS), p=(.25, .20, .25, .20, .10)))
    offsets, attack = MOTIFS[motif]
    while True:
        player = int(rng.choice((-1, 1)))
        tone = player if attack else -player
        dr, dc = DIRECTIONS[int(rng.integers(len(DIRECTIONS)))]
        r, c = map(int, rng.integers(0, 15, size=2))
        coordinates = [(r + k*dr, c + k*dc) for k in range(-1, max(offsets)+2)]
        if not all(0 <= x < 15 and 0 <= y < 15 for x, y in coordinates):
            continue
        motif_cells = [x*15+y for i, (x, y) in enumerate(coordinates, -1) if i in offsets]
        reserved = {x*15+y for x, y in coordinates}
        pool = [a for a in range(225) if a not in reserved]
        count = int(rng.integers(5, 10))
        counts = {1: count + int(player == -1), -1: count}
        stones = {1: [], -1: []}
        stones[tone] = motif_cells
        filler = iter(map(int, rng.choice(pool, size=sum(counts.values())-len(motif_cells), replace=False)))
        for side in (1, -1):
            stones[side].extend(next(filler) for _ in range(counts[side]-len(stones[side])))
            rng.shuffle(stones[side])
        moves = tuple(stones[1 if i % 2 == 0 else -1][i//2] for i in range(sum(counts.values())))
        try:
            state = reconstruct(moves)
        except ValueError:
            continue
        wins, attacks = reference_wins(state)
        expected = (bool(wins) and not attacks if motif == "attack_four" else
                    not wins and len(attacks) == 1 if motif == "defend_gap_four" else not (wins or attacks))
        if expected:
            return Opening("Tactical", motif, seed, moves)


def select(rng, current_stage, *, schedule=SCHEDULE, excluded=None):
    family = str(rng.choice(FAMILIES, p=schedule[current_stage]))
    while True:
        seed = int(rng.integers(2**63))
        if family == "Empty":
            return Opening("Empty", "empty_board", seed, ())
        child = np.random.default_rng(seed)
        opening = general(seed, child) if family == "General" else tactical(seed, child)
        key = canonical(reconstruct(opening.moves))
        if key not in held_out_keys() and (excluded is None or key not in excluded):
            return opening
