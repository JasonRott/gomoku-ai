from threading import Event

import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board, wins_at
from experiments.exp_004_gomoku.demo.session import choose
from experiments.exp_004_gomoku.phase_2.search import Config, WIN, estimate, ordered, profiles
from experiments.exp_004_gomoku.phase_3.enhanced.behavior import classical, softmax
from experiments.exp_004_gomoku.phase_4 import mcts
from experiments.exp_004_gomoku.phase_4.candidates import radius_2
from experiments.exp_004_gomoku.phase_4a.pilot import board_from_moves
from experiments.exp_004_gomoku.phase_4a.variants import decide_variant
from experiments.exp_004_gomoku.phase_4b.pilot import positions, replay, tactical_labels
from experiments.exp_004_gomoku.phase_4b.rollouts import PatternScores, actions_in, five_windows, win_mask
from experiments.exp_004_gomoku.phase_4b.variants import PATTERN, RANDOM, ROLLOUTS, TACTICAL, decide_rollout
from experiments.exp_004_gomoku.phase_6.policies import DEMO_NAMES, NAMES


def test_independent_case_labels():
    expected = {
        "white_diagonal_gap_win": ([64], [], []),
        "white_boundary_vertical_block": ([], [73], [73]),
        "black_antidiagonal_win_vs_threat": ([28, 98], [184], []),
        "white_horizontal_gap_block": ([], [127], [127]),
        "black_multiple_threats": ([], [78, 83], []),
    }
    for name, labels in expected.items():
        assert tactical_labels(board_from_moves(positions()[name]).snapshot()) == labels


@pytest.mark.parametrize("seed", [404, 405, 406])
def test_bitmask_against_legal_wins_at(seed):
    board = Board()
    rng = np.random.default_rng(seed)
    for _ in range(3):
        while board.winner is None:
            legal = board.legal_actions()
            candidates = radius_2(board)
            for side in (1, -1):
                stones = sum(1 << a for a, p in enumerate(board.cells) if p == side)
                available = sum(1 << a for a in candidates)
                actual = set(actions_in(win_mask(stones, available, five_windows(board.size))))
                expected = {a for a in legal if wins_at(board.cells, board.size, a, side)}
                assert actual == expected
            board.make(int(rng.choice(legal)))
        board = Board()


@pytest.mark.parametrize("name", ["empty", "quiet", "middle", "late", "black_multiple_threats"])
def test_pattern_scores_matches_phase_3(name):
    board = board_from_moves(positions()[name])
    model = PatternScores(board)
    rng = np.random.default_rng(9904)
    config = Config()
    for _ in range(4):
        candidates = ordered(board, config, board.legal_actions(), *profiles(board))
        side = board.player
        expected = []
        actual = model.scores(candidates, side, lambda: None)
        for action in candidates:
            board.make(action)
            try:
                if board.winner is not None:
                    expected.append(None)
                else:
                    expected.append(-estimate(*profiles(board), dict(config.weights)))
            finally:
                board.unmake()
        assert all(reference is None or score == reference for score, reference in zip(actual, expected, strict=True))
        action = int(rng.choice(candidates))
        board.make(action)
        if board.winner is not None:
            break
        model.update(action, side)


def test_softmax_normalization_stability_and_sampling():
    probabilities = softmax([10000., 10050., 9900.], 50.)
    np.testing.assert_allclose(probabilities, softmax([0., 50., -100.], 50.))
    assert np.isclose(probabilities.sum(), 1.) and np.all(probabilities > 0)
    a, b = [np.random.default_rng(504).choice(3, size=12, p=probabilities) for _ in range(2)]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("variant", [TACTICAL, PATTERN])
@pytest.mark.parametrize("name", list(positions()))
def test_rollout_matches_reference_trajectory_and_undo(variant, name):
    board = board_from_moves(positions()[name])
    rng, reference_rng = (np.random.default_rng(407) for _ in range(2))
    snapshot, history, initial_hash = board.snapshot(), board.history.copy(), board.hash
    old_make = board.make
    trajectory = []

    def check_move(action):
        state = board.snapshot()
        candidates = radius_2(board)
        assert action in candidates
        if variant == PATTERN:
            expected = classical("Pattern", state, reference_rng, 50.)
        else:
            wins = [a for a in state.legal_actions() if wins_at(state.cells, state.size, a, state.player)]
            blocks = [a for a in state.legal_actions() if wins_at(state.cells, state.size, a, -state.player)]
            expected = reference_rng.choice(wins or blocks or candidates)
        assert action == expected
        trajectory.append(action)
        old_make(action)

    board.make = check_move
    reward, plies = ROLLOUTS[variant](board, rng, lambda: None, "radius_2")
    assert rng.bit_generator.state == reference_rng.bit_generator.state
    assert len(trajectory) == plies and reward == replay(positions()[name] + trajectory) * snapshot.player
    assert (board.snapshot(), board.history, board.hash) == (snapshot, history, initial_hash)


@pytest.mark.parametrize("variant", list(ROLLOUTS))
def test_timed_and_cancelled_rollout_restores_board(variant, monkeypatch):
    board = board_from_moves(positions()["quiet"])
    state, history, initial_hash = board.snapshot(), board.history.copy(), board.hash
    event = Event()
    old_make = board.make

    def cancel_after_move(action):
        old_make(action)
        event.set()

    def check():
        if event.is_set():
            raise mcts.Cancelled

    board.make = cancel_after_move
    with pytest.raises(mcts.Cancelled):
        ROLLOUTS[variant](board, np.random.default_rng(404), check, "radius_2")
    assert (board.snapshot(), board.history, board.hash) == (state, history, initial_hash)

    times = iter((0., 0., 1., 1.))
    monkeypatch.setattr(mcts, "perf_counter", lambda: next(times))
    d = decide_rollout(variant, state, np.random.default_rng(404), simulations=8, seconds=.5)
    assert d.action in radius_2(board) and d.diagnostics["fallback"] and d.diagnostics["simulations"] == 0
    monkeypatch.setattr(mcts, "perf_counter", lambda: 0.)
    with pytest.raises(mcts.Cancelled):
        decide_rollout(variant, state, np.random.default_rng(404), cancelled=event)


@pytest.mark.parametrize("variant", list(ROLLOUTS))
def test_search_and_demo_preserve_parent_reward(variant):
    state = board_from_moves(positions()["direct_win"]).snapshot()
    seed = 404
    d = decide_rollout(variant, state,
                       np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0, 8, 0))), simulations=64)
    assert all(d.diagnostics["q_values"][a] == 1. for a in (109, 114))
    assert sum(d.diagnostics["visits"].values()) == 64
    if variant in (TACTICAL, PATTERN):
        assert variant in DEMO_NAMES and variant not in NAMES
        demo = choose(state, variant, Config(seconds=None), seed, 8, simulations=64)
        assert demo.action == d.action and demo.diagnostics["visits"] == d.diagnostics["visits"]
    else:
        old = decide_variant("C", state, np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0, 8, 0))),
                             simulations=64)
        assert old.action == d.action and old.diagnostics["q_values"] == d.diagnostics["q_values"]


def test_replay_rejects_post_terminal_and_illegal_moves():
    win = [0, 15, 1, 16, 2, 17, 3, 18, 4]
    assert replay(win) == 1
    for moves in (win[:-1], win + [19], [0, 0]):
        with pytest.raises(ValueError):
            replay(moves)
