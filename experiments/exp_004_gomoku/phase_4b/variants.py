"""Search settings shared by Phase 4B evaluation and the Demo."""
from time import perf_counter

from ..phase_4.mcts import Cancelled, search, uniform_rollout
from .rollouts import guided_rollout, pattern_rollout

RANDOM, TACTICAL, PATTERN = "Random MCTS", "Tactical MCTS", "Pattern MCTS"
ROLLOUTS = {RANDOM: uniform_rollout, TACTICAL: guided_rollout, PATTERN: pattern_rollout}


def decide_rollout(variant, state, rng, *, profile=False, **budget):
    policy = ROLLOUTS[variant]
    rollout_seconds = interrupted_seconds = calls = 0

    def measured(*args):
        nonlocal rollout_seconds, interrupted_seconds, calls
        start = perf_counter()
        try:
            result = policy(*args)
        except Cancelled:
            interrupted_seconds += perf_counter() - start
            raise
        rollout_seconds += perf_counter() - start
        calls += 1
        return result

    decision = search(state, rng, candidate_mode="radius_2", final_selection="visits_then_q",
                      collect_metrics=True, rollout_policy=measured if profile else policy, **budget)
    if profile:
        decision.diagnostics.update(rollout_calls=calls, rollout_seconds=rollout_seconds,
                                    interrupted_rollout_seconds=interrupted_seconds)
    return decision
