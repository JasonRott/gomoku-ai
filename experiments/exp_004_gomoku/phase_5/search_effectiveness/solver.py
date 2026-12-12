"""Independent finite-horizon Freestyle Gomoku win certificates."""
from functools import lru_cache
from itertools import combinations

SIZE = 15
FULL = (1 << (SIZE*SIZE))-1
AXES = tuple((dr*SIZE+dc, sum(1 << (r*SIZE+c) for r in range(SIZE) for c in range(SIZE)
                             if 0 <= r+4*dr < SIZE and 0 <= c+4*dc < SIZE))
             for dr,dc in ((0,1),(1,0),(1,1),(1,-1)))
PATTERNS = {n: [(group, tuple(i for i in range(5) if i not in group))
                for group in combinations(range(5),n)] for n in (3,4)}


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def actions(mask):
    return [bit.bit_length()-1 for bit in bits(mask)]


def supports(stones, empty, n):
    """Return empty cells in windows with n friendly stones and 5-n empty cells."""
    if stones.bit_count() < n:
        return 0
    found = 0
    for step, valid in AXES:
        shifted = [stones >> (i*step) for i in range(5)]
        vacancies = [empty >> (i*step) for i in range(5)]
        for occupied, gaps in PATTERNS[n]:
            match = valid
            for i in occupied:
                match &= shifted[i]
            if match:
                for i in gaps:
                    match &= vacancies[i]
                for i in gaps:
                    found |= match << (i*step)
    return found


@lru_cache(maxsize=100000)
def win_points(own, other):
    return supports(own, FULL ^ (own | other), 4)


def from_moves(moves):
    return tuple(sum(1 << a for a in moves[i::2]) for i in (0,1))


class Solver:
    def __init__(self):
        self.attack = lru_cache(maxsize=80000)(self.attack)
        self.defend = lru_cache(maxsize=80000)(self.defend)
        self.pruned_replies = 0
        self.explicit_replies = 0

    def attack(self, own, enemy, plies):
        """Existential attacker turn. Zero means no certified win within this horizon."""
        if win_points(own,enemy):
            return True
        if plies <= 1:
            return False
        return next(self.root_actions(own,enemy,plies), None) is not None

    def root_actions(self, own, enemy, plies):
        wins = win_points(own,enemy)
        if plies == 1:
            yield from bits(wins)
            return
        empty = FULL ^ (own | enemy)
        attacks = win_points(enemy,own)
        if attacks.bit_count() > 1:
            pool = wins
        else:
            pool = (attacks or empty) | wins
        if plies == 3 and not wins:
            # After a non-winning move, two simultaneous win points are necessary within 3 plies.
            # With one point the defender can occupy it. With none, any legal reply stops the 3-ply win.
            pool &= wins | supports(own,empty,3)
        for move in bits(pool):
            if move & wins or self.defend(own | move,enemy,plies-1):
                yield move

    def defend(self, own, enemy, plies):
        """Universal defender turn. Every legal reply must preserve a bounded attacker win."""
        empty = FULL ^ (own | enemy)
        if not empty or not plies or win_points(enemy,own):
            return False
        wins = win_points(own,enemy)
        if wins.bit_count() >= 2:
            self.pruned_replies += empty.bit_count()
            return True
        if wins:
            self.pruned_replies += empty.bit_count()-1
            self.explicit_replies += 1
            return self.attack(own,enemy | wins,plies-1)
        if plies == 2:
            return False
        for reply in bits(empty):
            self.explicit_replies += 1
            if not self.attack(own,enemy | reply,plies-1):
                return False
        return True

    def short_defenses(self, own, enemy):
        """All moves that refute an opponent win within 3 plies after this move (4-ply horizon)."""
        empty = FULL ^ (own | enemy)
        wins = win_points(own,enemy)
        return [move.bit_length()-1 for move in bits(empty)
                if move & wins or not self.attack(enemy, own | move, 3)]


def shape_axes(own, other, action):
    """Describe open straight threes/fours through a move. This is separate from proof labels."""
    row,col = divmod(action,SIZE)
    own |= 1 << action
    counts = [0,0]
    for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
        for n in (3,4):
            for start in range(-n+1,1):
                cells = [(row+(start+j)*dr,col+(start+j)*dc) for j in range(-1,n+1)]
                if not all(0 <= r < SIZE and 0 <= c < SIZE for r,c in cells):
                    continue
                lanes = [1 << (r*SIZE+c) for r,c in cells]
                if all(own & a for a in lanes[1:-1]) and not ((own | other) & (lanes[0] | lanes[-1])):
                    counts[n-3] += 1
                    break
    return tuple(counts)
