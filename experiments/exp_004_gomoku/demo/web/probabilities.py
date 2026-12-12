"""Uncalibrated W/D/L presentation for signed Gomoku search returns."""

from math import exp, isfinite
from typing import NamedTuple


class Estimate(NamedTuple):
    win: float
    draw: float
    loss: float

    @property
    def score(self):
        return self.win + .5*self.draw

    def black_view(self, player):
        return self if player == 1 else Estimate(self.loss,self.draw,self.win)


def estimate(q, ply, *, exact=None, size=15):
    if exact is not None:
        if exact not in (-1,0,1):
            return None
        return Estimate(float(exact==1),float(exact==0),float(exact==-1))
    if q is None or not isfinite(q) or not -1 <= q <= 1 or not 0 <= ply <= size*size:
        return None
    draw = exp(-(size*size-ply)/25) * (1-abs(q))
    return Estimate((1-draw+q)/2,draw,(1-draw-q)/2)
