"""Freestyle Gomoku, with one stone per transition."""
from dataclasses import dataclass
from functools import cache
from operator import index
from random import Random

import numpy as np

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
HASH_SEED = 4042026


@cache
def neighbors(size, radius):
    """Row-major Chebyshev neighborhoods, including the center cell."""
    return tuple(tuple(rr*size+cc for rr in range(max(0,r-radius),min(size,r+radius+1))
                       for cc in range(max(0,c-radius),min(size,c+radius+1)))
                 for r in range(size) for c in range(size))


@cache
def zobrist(size):
    rng = Random(HASH_SEED)
    return tuple((rng.getrandbits(64), rng.getrandbits(64)) for _ in range(size*size)), rng.getrandbits(64)


@dataclass(frozen=True)
class Snapshot:
    size: int
    cells: tuple[int, ...]
    player: int
    last_move: int | None
    winner: int | None  # None: ongoing, 0: draw

    def legal_actions(self):
        return tuple(a for a, x in enumerate(self.cells) if not x) if self.winner is None else ()

    def encode(self):
        own = np.asarray(self.perspective(), dtype=np.int8).reshape(self.size, self.size)
        mask = np.zeros(self.size*self.size, dtype=bool)
        mask[list(self.legal_actions())] = True
        return np.stack((own==1, own==-1)).astype(np.uint8), mask

    def perspective(self):
        return tuple(self.player * cell for cell in self.cells)


class Board:
    def __init__(self, size=15):
        if type(size) is not int or size < 1:
            raise ValueError("size must be a positive integer")
        self.size = size
        self.cells = [0]*(size*size)
        self.player = 1
        self.last_move = self.winner = None
        self.history = []
        self.hash = 0
        self._keys, self._turn_key = zobrist(size)

    def snapshot(self):
        return Snapshot(self.size, tuple(self.cells), self.player, self.last_move, self.winner)

    @classmethod
    def from_snapshot(cls, state):
        # Independent mutable search copy. Undo applies to moves made after copying.
        board = cls(state.size)
        board.cells[:] = state.cells
        board.player, board.last_move, board.winner = state.player, state.last_move, state.winner
        board.hash = board.recompute_hash()
        return board

    def legal_actions(self):
        return self.snapshot().legal_actions()

    def recompute_hash(self):
        value = self._turn_key if self.player == -1 else 0
        for a, p in enumerate(self.cells):
            if p:
                value ^= self._keys[a][p == -1]
        return value

    def make(self, action):
        if isinstance(action,(bool,np.bool_)):
            raise ValueError("Illegal action")
        try:
            action = index(action)
        except TypeError as exc:
            raise ValueError("Action must be an integer") from exc
        if self.winner is not None or not 0 <= action < len(self.cells) or self.cells[action]:
            raise ValueError("Illegal action")
        self.history.append((action,self.last_move,self.winner))
        self.cells[action] = self.player
        self.hash ^= self._keys[action][self.player == -1] ^ self._turn_key
        self.last_move = action
        if wins_at(self.cells,self.size,action,self.player):
            self.winner = self.player
        elif 0 not in self.cells:
            self.winner = 0
        self.player = -self.player

    def unmake(self):
        action,self.last_move,self.winner = self.history.pop()
        self.player = -self.player
        self.hash ^= self._keys[action][self.player == -1] ^ self._turn_key
        self.cells[action] = 0

    def reward(self, player):
        return 0 if self.winner is None else self.winner * player


def wins_at(cells, size, action, player):
    row,col = divmod(action,size)
    for dr,dc in DIRECTIONS:
        count = 1
        for sign in (-1,1):
            r,c = row+sign*dr,col+sign*dc
            while 0 <= r < size and 0 <= c < size and cells[r*size+c]==player:
                count += 1
                r,c = r+sign*dr,c+sign*dc
        if count>=5:
            return True
    return False


def full_scan(cells, size):
    """Independent reference using length-five windows."""
    for r in range(size):
        for c in range(size):
            player = cells[r*size+c]
            if not player:
                continue
            for dr,dc in DIRECTIONS:
                if (0 <= r+4*dr < size and 0 <= c+4*dc < size
                        and all(cells[(r+k*dr)*size+c+k*dc]==player for k in range(1,5))):
                    return player
    return None if 0 in cells else 0
