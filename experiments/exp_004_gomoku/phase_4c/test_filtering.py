from threading import Event

import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board, full_scan
from experiments.exp_004_gomoku.demo.session import choose
from experiments.exp_004_gomoku.phase_2.search import Config
from experiments.exp_004_gomoku.phase_4 import mcts
from experiments.exp_004_gomoku.phase_4.candidates import radius_2
from experiments.exp_004_gomoku.phase_4a.pilot import board_from_moves
from experiments.exp_004_gomoku.phase_4b.variants import TACTICAL, decide_rollout
from experiments.exp_004_gomoku.phase_4c.cases import WITNESS, positions, reference, reference_wins
from experiments.exp_004_gomoku.phase_4c.filtering import (
    FORCED_LOSS, MUST_BLOCK, WIN_NOW, tactical_filter, winning_actions,
)
from experiments.exp_004_gomoku.phase_4c.variants import DEMO_NAME, decide_variant
from experiments.exp_004_gomoku.phase_6.policies import DEMO_NAMES, NAMES


def state_at(name):
    return board_from_moves(positions()[name]).snapshot()


@pytest.mark.parametrize("name", list(positions()))
def test_complete_win_sets_and_radius(name):
    state = state_at(name)
    expected = []
    for side in (state.player, -state.player):
        wins = []
        for a in state.legal_actions():
            cells = list(state.cells)
            cells[a] = side
            if full_scan(cells, state.size) == side:
                wins.append(a)
        expected.append(tuple(wins))
    actual = winning_actions(state)
    assert actual == tuple(expected) == reference_wins(state)
    assert set(actual[0]) | set(actual[1]) <= set(radius_2(Board.from_snapshot(state)))


@pytest.mark.parametrize("variant", ["C1", "C2", "R1", "R2", "P2"])
@pytest.mark.parametrize("name, reason, value", [
    ("white_wins_despite_boundary_threat", WIN_NOW, 1.),
    ("unique_block", MUST_BLOCK, None),
    ("white_two_opponent_wins", FORCED_LOSS, -1.),
    ("direct_win", WIN_NOW, 1.),
])
def test_seeded_direct_tactical_decision(variant, name, reason, value):
    board = board_from_moves(positions()[name])
    state = board.snapshot()
    wins, attacks = reference_wins(state)
    for seed in (404, 405, 406):
        actual = decide_variant(variant, state, np.random.default_rng(seed), simulations=64, profile=True)
        expected = np.random.default_rng(seed).choice(wins or attacks)
        d = actual.diagnostics
        assert actual.action == expected
        assert d["exact_tactical_decision"] and not d["fallback"] and d["root_reason"] == reason
        assert d["root_exact_value"] == value and d["simulations"] == d["rollout_calls"] == 0
        assert d["q_values"] == dict.fromkeys(wins or attacks)
        assert board.snapshot() == state and board.winner is None


class FirstMove:
    def __init__(self, action):
        self.action = action
        self.rng = np.random.default_rng(404)

    def choice(self, actions, **kwargs):
        if self.action is not None:
            action, self.action = self.action, None
            assert action in actions
            return action
        return self.rng.choice(actions, **kwargs)


def test_fork_leaf_proof_stays_separate_from_board_terminal():
    state = state_at("quiet_black_creates_fork")
    def no_rollout(*args):
        pytest.fail("A proved loss leaf should not enter rollout")
    decision = mcts.search(state, FirstMove(WITNESS), simulations=1, candidate_mode="radius_2",
                           tactical_filter=tactical_filter, filter_in_tree=True,
                           rollout_policy=no_rollout, collect_metrics=True)
    d = decision.diagnostics
    assert d["q_values"][WITNESS] == 1 and d["exact_leaf_returns"] == {FORCED_LOSS: 1}
    assert d["terminal_leaves"] == 0 and d["visits"][WITNESS] == 1
    assert d["tree_depth_distribution"] == {1: 1} and d["rollout_length_distribution"] == {0: 1}
    assert state.winner is None


def test_first_visit_executes_only_defense_before_random_rollout():
    state = state_at("quiet_black_creates_fork")
    def observe(board, rng, check, mode):
        assert board.history[-2][0] == 109 and board.last_move == WITNESS
        assert board.player == state.player and board.winner is None
        return .5, 1
    d = mcts.search(state, FirstMove(109), simulations=1, candidate_mode="radius_2",
                    tactical_filter=tactical_filter, filter_in_tree=True,
                    rollout_policy=observe, collect_metrics=True).diagnostics
    assert d["q_values"][109] == .5 and d["in_tree_filtered"] == {MUST_BLOCK: 1}
    assert d["tree_depth_distribution"] == {2: 1} and d["tree_candidate_reduction"] > 0


def test_exact_plus_one_backs_up_as_minus_one():
    state = state_at("unique_block")
    def in_tree_only(board, actions):
        return tactical_filter(board, actions) if board.history else mcts.NodeTactics(actions)
    bad = 94
    d = mcts.search(state, FirstMove(bad), simulations=1, candidate_mode="radius_2",
                    tactical_filter=in_tree_only, filter_in_tree=True, collect_metrics=True).diagnostics
    assert d["q_values"][bad] == -1 and d["exact_leaf_returns"] == {WIN_NOW: 1}
    assert d["terminal_leaves"] == 0


def test_revisited_proof_cached_and_never_calls_rollout():
    state = Board(2).snapshot()
    classified = []
    def classify(board, legal):
        classified.append(board.snapshot())
        assert board.winner is None
        if board.last_move is None:
            return mcts.NodeTactics(legal)
        return mcts.NodeTactics(legal, FORCED_LOSS, -1.)
    def no_rollout(*args):
        pytest.fail("A proved leaf should not sample a rollout")
    d = mcts.search(state, np.random.default_rng(404), simulations=7, candidate_mode="radius_2",
                    tactical_filter=classify, filter_in_tree=True,
                    rollout_policy=no_rollout, collect_metrics=True).diagnostics
    assert len(classified) == 2 and d["in_tree_checks"] == 1
    assert d["in_tree_filtered"] == {FORCED_LOSS: 1} and d["exact_leaf_returns"] == {FORCED_LOSS: 7}
    assert d["visits"] == {0: 7} and d["q_values"] == {0: 1.}


def test_timeout_and_cancellation_separate_from_direct_decision(monkeypatch):
    clock = iter((0., 0., 1., 1.))
    monkeypatch.setattr(mcts, "perf_counter", lambda: next(clock))
    quiet = state_at("quiet")
    timed = decide_variant("C2", quiet, np.random.default_rng(404), seconds=.5)
    assert timed.diagnostics["fallback"] and timed.diagnostics["timeout"]
    assert timed.diagnostics["simulations"] == 0 and not timed.diagnostics["exact_tactical_decision"]
    event = Event()
    monkeypatch.setattr(mcts, "perf_counter", lambda: 0.)
    event.set()
    with pytest.raises(mcts.Cancelled):
        decide_variant("C2", state_at("direct_win"), np.random.default_rng(404), cancelled=event)


def test_interrupt_after_filter_undoes_forced_path():
    original = state_at("quiet_black_creates_fork")
    restored = []
    def cancel_rollout(board, rng, check, mode):
        restored.append(board)
        raise mcts.Cancelled
    result = mcts.search(original, FirstMove(109), simulations=2, candidate_mode="radius_2",
                         tactical_filter=tactical_filter, filter_in_tree=True,
                         rollout_policy=cancel_rollout, collect_metrics=True)
    assert restored[0].snapshot() == original and restored[0].history == []
    assert restored[0].hash == restored[0].recompute_hash()
    assert result.diagnostics["fallback"] and result.diagnostics["simulations"] == 0


def test_root_only_equals_baseline_in_quiet_and_demo_uses_c2():
    state = state_at("quiet_black_allows_fork")
    assert 1 in reference("quiet_black_allows_fork", state)[3]
    root_only = decide_variant("C1", state, np.random.default_rng(404), simulations=16)
    baseline = decide_rollout(TACTICAL, state, np.random.default_rng(404), simulations=16)
    assert root_only.action == baseline.action and root_only.diagnostics["visits"] == baseline.diagnostics["visits"]
    assert root_only.diagnostics["q_values"] == baseline.diagnostics["q_values"]
    state = state_at("direct_win")
    expected = decide_variant("C2", state, np.random.default_rng(np.random.SeedSequence(404, spawn_key=(0, 8, 0))))
    actual = choose(state, DEMO_NAME, Config(seconds=None), 404, 8)
    assert DEMO_NAME in DEMO_NAMES and DEMO_NAME not in NAMES
    assert actual.action == expected.action and actual.diagnostics["root_reason"] == WIN_NOW
