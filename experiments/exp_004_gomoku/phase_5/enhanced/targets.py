"""Explicit policy masks and independent exact and observed value labels."""
from dataclasses import dataclass, replace

import numpy as np
import torch

from ...learning.storage import augment
from ...phase_4c.filtering import FORCED_LOSS


@dataclass(frozen=True)
class Sample:
    board: bytes
    policy: bytes
    outcome: int
    policy_valid: bool
    source: str
    exact: bool
    terminal_outcome: int


def policy_target(state, diagnostics):
    reason = diagnostics["root_tactic"]
    policy = np.zeros(state.size**2, dtype=np.float32)
    if reason == FORCED_LOSS:
        return policy, False
    weights = diagnostics["probabilities"] if reason else diagnostics["visits"]
    for action, weight in weights.items():
        policy[action] = weight
    if not policy.sum():
        raise ValueError("Searched positions need completed simulations")
    policy /= policy.sum()
    return policy, True


def training_sample(state, diagnostics, winner):
    policy, valid = policy_target(state, diagnostics)
    observed = winner*state.player
    exact = diagnostics.get("exact_value")
    return Sample((np.asarray(state.cells, np.int8)*state.player).tobytes(), policy.tobytes(),
                  observed if exact is None else int(exact), valid, diagnostics["root_tactic"] or "search",
                  exact is not None, observed)


def augment_sample(sample, sym):
    transformed = augment(sample, sym)
    return replace(sample, board=transformed.board, policy=transformed.policy)


def policy_terms(logits, legal, pi):
    logs = logits.masked_fill(~legal, -torch.inf).log_softmax(1).masked_fill(~legal, 0.)
    return -(pi*logs).sum(1)


def masked_policy_mean(terms, valid):
    return (terms*valid).sum()/valid.sum().clamp_min(1)
