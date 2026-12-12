"""Reversible Phase 2 pattern profiles using the Phase 4B affected-axis index."""

from functools import lru_cache

from ..phase_2.patterns import Threat, analyze_line, lines
from ..phase_4b.rollouts import axes_at


@lru_cache(maxsize=65536)
def axis_profiles(axis, raw):
    return tuple(tuple(Threat(t.kind,tuple(axis[i] for i in t.stones),
                              frozenset(axis[i] for i in t.points),frozenset(axis[i] for i in t.defense))
                       for t in analyze_line(raw if side == 1 else tuple(-p for p in raw)))
                 for side in (1,-1))


class IncrementalPatterns:
    def __init__(self, board):
        self.axes = lines(board.size)
        self.affected = axes_at(board.size)
        self.values = [tuple(board.cells[a] for a in line) for line in self.axes]
        self.active = ({},{})
        for index,raw in enumerate(self.values):
            self._set(index,raw)
        self.history = []

    def _set(self, index, raw):
        self.values[index] = raw
        for active,threats in zip(self.active,axis_profiles(self.axes[index],raw),strict=True):
            if threats:
                active[index] = threats
            else:
                active.pop(index,None)

    def make(self, action, side):
        frame = []
        for index,offset in self.affected[action]:
            raw = self.values[index]
            frame.append((index,raw))
            self._set(index,raw[:offset]+(side,)+raw[offset+1:])
        self.history.append(frame)

    def unmake(self):
        for index,raw in self.history.pop():
            self._set(index,raw)

    def profiles(self, side):
        order = self.active if side == 1 else self.active[::-1]
        return tuple([t for index in sorted(active) for t in active[index]] for active in order)
