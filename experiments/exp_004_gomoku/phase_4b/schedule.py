"""Pilot replication counts selected from the first-round costs."""
from itertools import combinations, product

from .variants import PATTERN, RANDOM, ROLLOUTS, TACTICAL

TIME_CAP = 1_000_000
EXTERNAL = ("Tactical", "Pattern Heuristic")
INTERNAL = tuple(combinations(ROLLOUTS, 2))
PRIMARY = (*INTERNAL, *product(ROLLOUTS, EXTERNAL))
TACTICAL_REPLICATION = ((RANDOM, TACTICAL), (TACTICAL, PATTERN))

SCHEDULE = (
    dict(opening="middle", budget=256, seconds=None, pairs=PRIMARY),
    dict(opening="quiet", budget=256, seconds=None, pairs=TACTICAL_REPLICATION),
    dict(opening="middle", budget=64, seconds=None, pairs=INTERNAL),
    dict(opening="middle", budget=1024, seconds=None, pairs=((RANDOM, TACTICAL),)),
    dict(opening="middle", budget=TIME_CAP, seconds=.5, pairs=PRIMARY),
    dict(opening="middle", budget=TIME_CAP, seconds=2., pairs=INTERNAL),
)
