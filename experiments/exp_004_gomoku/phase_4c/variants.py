"""Phase 4C paired variants using the Phase 4B rollout adapters."""
from ..phase_4b.variants import PATTERN, RANDOM, TACTICAL, decide_rollout
from .filtering import tactical_filter

DEMO_NAME = "Tactical-filtered MCTS"
VARIANTS = {
    "C0": (TACTICAL, "none"),
    "C1": (TACTICAL, "root"),
    "C2": (TACTICAL, "all"),
    "R0": (RANDOM, "none"),
    "R1": (RANDOM, "root"),
    "R2": (RANDOM, "all"),
    "P2": (PATTERN, "all"),
}


def decide_variant(variant, state, rng, **budget):
    rollout, mode = VARIANTS[variant]
    options = dict(tactical_filter=tactical_filter, filter_in_tree=mode == "all") if mode != "none" else {}
    return decide_rollout(rollout, state, rng, **options, **budget)
