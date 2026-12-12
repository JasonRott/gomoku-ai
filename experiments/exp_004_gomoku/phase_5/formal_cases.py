"""Fixed independent tactical and match boards for the 1,000-game run."""
from functools import cache

import numpy as np

from ..core.board import full_scan
from ..phase_4c.cases import positions
from .curriculum import canonical, reconstruct

CASE_SEED = 7604
OPENING_SEEDS = {"quiet_core": 7610, "corner_edge": 7611, "distributed": 7612}


def complete_wins(state):
    """Test placing each legal stone with the independent full five-window scan."""
    cells = list(state.cells)
    found = ([], [])
    for a in state.legal_actions():
        for side, result in zip((state.player, -state.player), found, strict=True):
            cells[a] = side
            if full_scan(cells, state.size) == side:
                result.append(a)
        cells[a] = 0
    return tuple(tuple(group) for group in found)


def kind(wins, threats):
    if wins:
        return "win"
    if len(threats) == 1:
        return "block"
    if threats:
        return "multiple"
    return "quiet"


def padded_case(rng, expected, player, anchor, direction, offsets):
    """13 stones per color, plus one black stone for a white-to-move case."""
    r, c = anchor
    dr, dc = direction
    support = [(r+i*dr, c+i*dc) for i in offsets]
    assert all(0 <= rr < 15 and 0 <= cc < 15 for rr, cc in support)
    protected = {(r+i*dr, c+i*dc) for i in range(-2, 7)}
    free = [a for a in range(225) if divmod(a, 15) not in protected]
    tone = player if expected == "win" else -player
    base = {1: [], -1: []}
    base[tone] = [15*rr+cc for rr, cc in support]
    n = 26 + int(player == -1)
    for _ in range(1000):
        filler = iter(map(int, rng.choice(free, n-len(support), replace=False)))
        stones = {side: cells + [next(filler) for _ in range(13+int(side == 1 and player == -1)-len(cells))]
                  for side, cells in base.items()}
        for group in stones.values():
            rng.shuffle(group)
        moves = tuple(stones[1 if j % 2 == 0 else -1][j//2] for j in range(n))
        try:
            state = reconstruct(moves)
        except ValueError:
            continue
        wins, threats = complete_wins(state)
        if kind(wins, threats) == expected and (expected != "win" or not threats):
            return moves
    raise ValueError(f"Could not construct {expected} at {anchor}")


@cache
def fixed_cases():
    rng = np.random.default_rng(CASE_SEED)
    added = {
        "black_horizontal_edge_win": ("win", 1, (0,0), (0,1), (0,1,2,3)),
        "white_vertical_gap_win": ("win", -1, (4,14), (1,0), (0,1,3,4)),
        "black_diagonal_gap_win": ("win", 1, (9,9), (1,1), (0,1,3,4)),
        "white_antidiagonal_edge_win": ("win", -1, (0,14), (1,-1), (0,1,2,3)),
        "white_horizontal_gap_block": ("block", -1, (10,4), (0,1), (0,1,3,4)),
        "black_vertical_edge_block": ("block", 1, (0,0), (1,0), (0,1,2,3)),
        "white_diagonal_gap_block": ("block", -1, (4,4), (1,1), (0,2,3,4)),
        "black_antidiagonal_gap_block": ("block", 1, (10,4), (1,-1), (0,1,3,4)),
        "black_multi_horizontal": ("multiple", 1, (13,4), (0,1), (0,1,2,3)),
        "white_multi_antidiagonal": ("multiple", -1, (3,10), (1,-1), (0,1,2,3)),
        "distributed_black": ("quiet", 1, (0,0), (0,1), ()),
        "distributed_white": ("quiet", -1, (0,0), (0,1), ()),
    }
    cases = dict(positions())
    for name, spec in added.items():
        cases["new_"+name] = padded_case(rng, *spec)
    assert len({canonical(reconstruct(m)) for m in cases.values()}) == len(cases)
    return cases


def openings():
    cases = fixed_cases()
    return {"quiet_core": cases["quiet"], "corner_edge": cases["edge_opening"],
            "distributed": cases["new_distributed_black"]}
