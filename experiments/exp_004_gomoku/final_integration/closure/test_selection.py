"""Closure-specific invariants for inference, certificates and frozen settings."""

from threading import Event
from time import sleep

import numpy as np
import pytest

from ...core.board import Board
from ...phase_4.mcts import Cancelled
from ...phase_5.curriculum import reconstruct
from ...phase_7d import validation
from ...phase_7d.proofs import Proof, verify
from ..registry import Budget, STRATEGIES, decide, unavailable
from .selection import BACKEND, S2, S3


def uniform(requests):
    return [(np.ones(len(actions)) / len(actions), 0.) for _, actions in requests]


def test_root_vcf_decides_with_verified_certificate_and_no_visits():
    moves = [108, 0, 109, 14, 110, 224]
    state = reconstruct(moves)
    result = validation.decide(state, np.random.default_rng(7), "latest", BACKEND,
                               "S3", seconds=3., recorder=uniform)
    proof = result.diagnostics["proof"]
    assert proof.value == 1 and proof.move == result.action and verify(state, proof)
    assert not verify(state, Proof(-1, "complete", proof.children))
    assert result.diagnostics["simulations"] == 0
    assert not result.diagnostics["fallback"]
    assert not result.diagnostics["visits"]
    assert reconstruct(moves) == state


def test_unknown_vcf_uses_s2_and_charges_shared_clock(monkeypatch):
    state = reconstruct([112, 113])
    time = iter([10., 10.25])
    monkeypatch.setattr(validation, "perf_counter", lambda: next(time))
    observed = []
    original = validation.puct_requests

    def unknown(board, *, seconds, cancelled):
        assert board == state and seconds == pytest.approx(.3)
        return None, {"seconds": .25}

    def measured(*args, **kwargs):
        observed.append(kwargs["seconds"])
        assert kwargs["solved"] is not None
        return original(*args, **dict(kwargs, seconds=None))

    monkeypatch.setattr(validation, "vcf", unknown)
    monkeypatch.setattr(validation, "puct_requests", measured)
    s3 = validation.decide(state, np.random.default_rng(7), "latest", BACKEND, "S3",
                           simulations=4, seconds=3., recorder=uniform)
    monkeypatch.undo()
    s2 = validation.decide(state, np.random.default_rng(7), "latest", BACKEND, "S2",
                           simulations=4, recorder=uniform)
    assert observed == [2.75]
    assert s3.action == s2.action
    assert s3.diagnostics["visits"] == s2.diagnostics["visits"]


def test_cancellation_and_terminal_stop_before_inference():
    event = Event()
    event.set()
    with pytest.raises(Cancelled):
        validation.decide(reconstruct([]), np.random.default_rng(0), "latest", BACKEND, "S3",
                          cancelled=event)
    board = Board()
    for action in (0, 15, 1, 16, 2, 17, 3, 18, 4):
        board.make(action)
    terminal = board.snapshot()
    with pytest.raises(ValueError, match="terminal"):
        validation.decide(terminal, np.random.default_rng(0), "latest", BACKEND, "S3")


def test_cancelled_during_inference_discards_decision():
    event = Event()
    state = reconstruct([112, 113])

    def interrupt(requests):
        event.set()
        return uniform(requests)

    with pytest.raises(Cancelled):
        validation.decide(state,np.random.default_rng(0),"latest",BACKEND,"S2",
                          simulations=4,recorder=interrupt,cancelled=event)
    assert state == reconstruct([112, 113])


def test_cold_inference_counts_against_search_budget(monkeypatch):
    state = reconstruct([112, 113])

    def cold(*args):
        sleep(.06)
        return uniform

    monkeypatch.setattr(validation, "inference", cold)
    result = validation.decide(state,np.random.default_rng(0),"latest",BACKEND,"S2",
                               simulations=32,seconds=.02)
    assert result.action in state.legal_actions()
    assert result.diagnostics["simulations"] == 0
    assert result.diagnostics["fallback"]


def test_cuda_is_explicit_and_does_not_substitute_a_cpu_strategy():
    assert S2 == "S2/latest" and S3 == "S3/latest"
    assert STRATEGIES["latest-s2"].artifact == STRATEGIES["latest-s3"].artifact == "latest"
    assert unavailable("latest-s3", "cpu")
    with pytest.raises(ValueError, match="CUDA"):
        decide("latest-s3", reconstruct([]), Budget(simulations=1), np.random.default_rng(0))
