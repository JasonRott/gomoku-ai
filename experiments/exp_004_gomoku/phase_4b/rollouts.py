"""Phase 4B rollout policies for the Phase 4A Radius 2 UCT engine."""
from functools import cache, lru_cache

from ..core.board import DIRECTIONS
from ..phase_2.patterns import FOURS, THREES, WEIGHTS, Threat, analyze_line, compound_counts, lines
from ..phase_2.search import WIN, center_key
from ..phase_3.enhanced.behavior import softmax
from ..phase_4.candidates import action_at_rank, radius_frontier, radius_masks

TEMPERATURE = 50.


def actions_in(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@cache
def five_windows(size):
    """One mask of valid five-window origins per direction, with no row wrap."""
    windows = []
    for dr, dc in DIRECTIONS:
        starts = sum(1 << (r * size + c) for r in range(size) for c in range(size)
                     if 0 <= r + 4 * dr < size and 0 <= c + 4 * dc < size)
        windows.append((dr * size + dc, starts))
    return tuple(windows)


def win_mask(stones, empty, windows):
    """Project every four-of-five window's missing position onto the board."""
    wins = 0
    for step, starts in windows:
        if not starts:
            continue
        a, b, c, d, e = stones, stones >> step, stones >> (2 * step), stones >> (3 * step), stones >> (4 * step)
        ab, cd = a & b, c & d
        de = d & e
        wins |= starts & b & cd & e
        wins |= (starts & a & cd & e) << step
        wins |= (starts & ab & de) << (2 * step)
        wins |= (starts & ab & c & e) << (3 * step)
        wins |= (starts & ab & cd) << (4 * step)
    return wins & empty


@cache
def axes_at(size):
    entries = [[] for _ in range(size * size)]
    for axis, cells in enumerate(lines(size)):
        for offset, action in enumerate(cells):
            entries[action].append((axis, offset))
    return tuple(tuple(entry) for entry in entries)


@lru_cache(maxsize=65536)
def line_terms(axis, values):
    """The additive Phase 2 weights and the actual threats needed by compound_counts."""
    result = []
    for side in (1, -1):
        profile = analyze_line(values if side == 1 else tuple(-x for x in values))
        base = sum(WEIGHTS[threat.kind] for threat in profile)
        fours, threes = [], []
        for threat in profile:
            if threat.kind in FOURS or threat.kind in THREES:
                target = fours if threat.kind in FOURS else threes
                target.append(Threat(threat.kind, tuple(axis[i] for i in threat.stones), frozenset(),
                                     frozenset(axis[i] for i in threat.defense)))
        result.append((base, tuple(fours), tuple(threes)))
    return tuple(result)


class PatternScores:
    """Evaluate hypothetical placements by changing only their intersecting axes."""
    def __init__(self, board):
        self.axes = lines(board.size)
        self.affected = axes_at(board.size)
        self.values = [tuple(board.cells[a] for a in axis) for axis in self.axes]
        self.terms = [line_terms(axis, values) for axis, values in zip(self.axes, self.values, strict=True)]

    def changes(self, action, side):
        for i, offset in self.affected[action]:
            values = self.values[i]
            updated = values[:offset] + (side,) + values[offset+1:]
            yield i, updated, line_terms(self.axes[i], updated)

    def update(self, action, side):
        for i, values, terms in self.changes(action, side):
            self.values[i], self.terms[i] = values, terms

    def scores(self, candidates, side, check):
        # Phase 3 uses -estimate from the next player's perspective. Clipping is odd.
        bases = [sum(entry[i][0] for entry in self.terms) for i in range(2)]
        active = {i: entry for i, entry in enumerate(self.terms) if any(t[1] or t[2] for t in entry)}
        scores = []
        for action in candidates:
            check()
            totals = bases.copy()
            compounds = active.copy()
            for i, _, terms in self.changes(action, side):
                for j in range(2):
                    totals[j] += terms[j][0] - self.terms[i][j][0]
                if any(t[1] or t[2] for t in terms):
                    compounds[i] = terms
                else:
                    compounds.pop(i, None)
            if compounds:
                for j in range(2):
                    fours = [t for entry in compounds.values() for t in entry[j][1]]
                    threes = [t for entry in compounds.values() for t in entry[j][2]]
                    totals[j] += sum(WEIGHTS[k] for k in compound_counts(fours, threes))
            score = side * (totals[0] - totals[1])
            scores.append(max(-WIN+1, min(WIN-1, score)))
        return scores


@cache
def center_priorities(size):
    return tuple(center_key(size, a) for a in range(size * size))


def guided_rollout(board, rng, check, candidate_mode, *, pattern=False):
    if candidate_mode != "radius_2":
        raise ValueError("Phase 4B rollout requires the Radius 2 candidate space")
    player = board.player
    masks = radius_masks(board.size)
    occupied, nearby = radius_frontier(board, masks)
    black = sum(1 << a for a, stone in enumerate(board.cells) if stone == 1)
    stones = {1: black, -1: occupied ^ black}
    windows = five_windows(board.size)
    plies = 0
    model = None
    priorities = center_priorities(board.size) if pattern else None
    try:
        while board.winner is None:
            check()
            side = board.player
            legal = nearby & ~occupied
            wins = win_mask(stones[side], legal, windows)
            forced = wins or win_mask(stones[-side], legal, windows)
            if forced or not pattern:
                pool = forced or legal
                action = action_at_rank(pool, int(rng.integers(pool.bit_count())))
            else:
                candidates = sorted(actions_in(legal), key=priorities.__getitem__)
                if model is None:
                    model = PatternScores(board)
                # At one remaining empty cell the single score is immaterial to sampling.
                scores = model.scores(candidates, side, check) if len(candidates) > 1 else [0.]
                action = int(rng.choice(candidates, p=softmax(scores, TEMPERATURE)))
            board.make(action)
            plies += 1
            bit = 1 << action
            occupied |= bit
            stones[side] |= bit
            nearby |= masks[action]
            if model is not None and board.winner is None:
                model.update(action, side)
        return board.reward(player), plies
    finally:
        for _ in range(plies):
            board.unmake()


def pattern_rollout(board, rng, check, candidate_mode):
    return guided_rollout(board, rng, check, candidate_mode, pattern=True)
