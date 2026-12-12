"""Frozen settings and held-out state identity for Enhanced AlphaZero."""
import csv
import json
from functools import cache
from pathlib import Path

from ..curriculum import canonical, reconstruct
from ..formal_cases import fixed_cases, openings

MODE = "enhanced_az_v1"
INIT = 7861
EXPERT_SEED = 7862
PILOT_SEED = 7863
FORMAL_SEED = 7864
SCHEDULE = {"A": (.30, .40, .30), "B": (.60, .25, .15), "C": (.80, .10, .10)}
RESULTS = Path(__file__).resolve().parents[1]/"results"
TEACHER = (Path(__file__).resolve().parents[2]/"runs/phase3_extension/enhanced/transition_1000000.model.pt")
TEACHER_SHA = "daffb6c2a4a9def5e81faba5a41bef9bd2a9019c866c7f29e4e86b118b950c27"
TARGET_COLUMNS = ("source", "policy_valid", "value_source", "value_target", "terminal_outcome",
                  "simulations", "candidates", "coverage", "internal_exact", "internal_singletons",
                  "guidance_seconds", "guidance_tv", "noise_tv")


def guidance(games):
    return .5 * max(0., 1. - games / 2400)


@cache
def excluded_states():
    prefixes = list((fixed_cases() | openings()).values())
    with (RESULTS/"formal_1000/holdout_games.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            moves = json.loads(row["moves"])
            prefixes.extend(moves[:i] for i in range(1, len(moves)))
    return {canonical(reconstruct(p)) for p in prefixes if p}
