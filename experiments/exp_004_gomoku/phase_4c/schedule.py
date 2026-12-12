"""Budget-matched color pairs selected for the Phase 4C pilot."""
from itertools import combinations

from ..phase_4b.pilot import positions

TIME_CAP = 1_000_000
OPENINGS = {
    "middle": positions()["middle"],
    "split": [48, 50, 49, 64, 176, 175, 160, 191],
    "corner": [16, 15, 32, 30, 17, 1, 47, 48, 31, 62],
}
OPENING_SEEDS = {"middle": 6404, "split": 6405, "corner": 6406}
MAIN = tuple(combinations(("C0", "C1", "C2"), 2))
CONTROL = (("C2", "R2"), ("C2", "P2"), ("C2", "Tactical"), ("C2", "Pattern Heuristic"))

SCHEDULE = (
    *((opening, seed, 256, None, MAIN) for opening, seed in OPENING_SEEDS.items()),
    ("middle", OPENING_SEEDS["middle"], 256, None, CONTROL),
    ("corner", OPENING_SEEDS["corner"], 64, None, MAIN),
    *((opening, OPENING_SEEDS[opening], 1024, None, (("C1", "C2"),)) for opening in ("middle", "corner")),
    *((opening, seed, TIME_CAP, .5, MAIN) for opening, seed in OPENING_SEEDS.items()),
    ("middle", OPENING_SEEDS["middle"], TIME_CAP, .5, CONTROL),
    ("middle", OPENING_SEEDS["middle"], TIME_CAP, 2., (("C1", "C2"), ("C2", "P2"))),
    ("split", OPENING_SEEDS["split"], TIME_CAP, 2., (("C1", "C2"),)),
)
