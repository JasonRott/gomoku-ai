"""Phase 4A search settings shared by the pilot and policy adapters."""
from ..phase_4.mcts import search

VARIANTS = {
    "A": ("full_legal", "max_visits"),
    "B": ("radius_2", "max_visits"),
    "C": ("radius_2", "visits_then_q"),
}
RADIUS_UCT_NAME = "UCT Radius 2 + Visits then Q"


def decide_variant(variant, state, rng, **budget):
    candidate_mode, final_selection = VARIANTS[variant]
    return search(state, rng, candidate_mode=candidate_mode, final_selection=final_selection,
                  collect_metrics=True, **budget)
