from threading import Event
import sqlite3

import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.demo.session import choose
from experiments.exp_004_gomoku.phase_2.search import Config
from experiments.exp_004_gomoku.phase_4 import mcts
from experiments.exp_004_gomoku.phase_4.candidates import full_legal, radius_2
from experiments.exp_004_gomoku.phase_6.policies import DEMO_NAMES, NAMES

from experiments.exp_004_gomoku.phase_4a.pilot import board_from_moves, positions, run_units, tactical_labels
from experiments.exp_004_gomoku.phase_4a.variants import RADIUS_UCT_NAME, decide_variant


def direct_radius(board):
    occupied = [divmod(a, board.size) for a, stone in enumerate(board.cells) if stone]
    return tuple(a for a in board.legal_actions()
                 if any(max(abs(r - a // board.size), abs(c - a % board.size)) <= 2 for r, c in occupied))


def test_candidate_geometry_h8_boundary_and_undo():
    board = Board()
    assert radius_2(board) == (112,)
    assert full_legal(board) == tuple(range(225)) == board.snapshot().legal_actions()
    board.make(0)
    assert radius_2(board) == (1, 2, 15, 16, 17, 30, 31, 32)
    board.make(224)
    assert radius_2(board) == direct_radius(board)
    assert full_legal(board) == tuple(range(1, 224))
    board.unmake()
    board.unmake()
    assert radius_2(board) == (112,) and board.hash == board.recompute_hash() == 0


@pytest.mark.parametrize("name, expected", [("direct_win", ([109, 114], [])), ("unique_block", ([], [114]))])
def test_tactical_moves_are_present_without_forcing_them(name, expected):
    board = board_from_moves(positions()[name])
    assert tactical_labels(board.snapshot()) == expected
    candidates = radius_2(board)
    assert candidates == direct_radius(board)
    assert set(expected[0] + expected[1]) < set(candidates)


def test_rollout_candidate_updates_and_snapshot_restoration():
    board = board_from_moves(positions()["edge_opening"])
    old = board.snapshot(), board.hash, board.history.copy()
    rng = np.random.default_rng(404)
    control = np.random.default_rng(404)
    events = []
    original_make = board.make

    def checked_make(action):
        expected = direct_radius(board)
        assert action == expected[control.integers(len(expected))]
        original_make(action)
        events.append(board.winner)

    board.make = checked_make
    reward, plies = mcts.uniform_rollout(board, rng, lambda: None, "radius_2")
    assert plies == len(events) > 0 and events[-1] is not None
    assert reward == events[-1] * old[0].player
    assert (board.snapshot(), board.hash, board.history) == old

    def interrupt():
        if len(board.history) > len(old[2]) + 2:
            raise mcts.Cancelled

    rng = np.random.default_rng(405)
    control = np.random.default_rng(405)
    with pytest.raises(mcts.Cancelled):
        mcts.uniform_rollout(board, rng, interrupt, "radius_2")
    assert (board.snapshot(), board.hash, board.history) == old


def test_final_visits_then_q_and_uniform_seeded_tie_break():
    root = {0: mcts.Edge(0, 1, 1), 1: mcts.Edge(0, 2, -2), 2: mcts.Edge(0, 2, 0)}
    assert mcts.final_action(root, np.random.default_rng(404), "visits_then_q") == 2
    root[3] = mcts.Edge(0, 2, 0)
    for seed in range(32):
        expected = np.random.default_rng(seed).choice([2, 3])
        assert mcts.final_action(root, np.random.default_rng(seed), "visits_then_q") == expected
        baseline = np.random.default_rng(seed).choice([1, 2, 3])
        assert mcts.final_action(root, np.random.default_rng(seed), "max_visits") == baseline


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_terminal_backup_and_visit_diagnostics(variant):
    board = board_from_moves(positions()["direct_win"])
    state = board.snapshot()
    decision = decide_variant(variant, state, np.random.default_rng(404), simulations=256)
    diag = decision.diagnostics
    assert diag["simulations"] == sum(diag["visits"].values()) == 256
    assert diag["q_values"][109] == diag["q_values"][114] == 1
    assert diag["revisited_simulations"] == 256 - sum(v > 0 for v in diag["visits"].values())
    assert sum(diag["tree_depth_distribution"].values()) == sum(diag["rollout_length_distribution"].values()) == 256
    again = decide_variant(variant, state, np.random.default_rng(404), simulations=256)
    assert again.action == decision.action
    assert {k: v for k, v in again.diagnostics.items() if k != "seconds"} == {
        k: v for k, v in diag.items() if k != "seconds"}
    assert board.snapshot() == state


def test_two_ply_backup_and_recalculated_child_candidates():
    state = Board(2).snapshot()
    def sample(board, rng, check, mode):
        check()
        return .5, 0
    result = mcts.search(state, np.random.default_rng(404), simulations=4, candidate_mode="radius_2",
                         rollout_policy=sample, collect_metrics=True)
    assert result.diagnostics["tree_depth_distribution"] == {1: 1, 2: 3}
    assert result.diagnostics["q_values"] == {0: .25}


def test_time_and_cancellation_preserve_random_fallback(monkeypatch):
    state = board_from_moves(positions()["edge_opening"]).snapshot()
    time_values = iter((0., 0., 1., 1.))
    monkeypatch.setattr(mcts, "perf_counter", lambda: next(time_values))
    decision = decide_variant("C", state, np.random.default_rng(405), simulations=8, seconds=.5)
    assert decision.diagnostics["fallback"] and decision.diagnostics["simulations"] == 0
    assert decision.action == np.random.default_rng(405).choice(direct_radius(Board.from_snapshot(state)))
    monkeypatch.setattr(mcts, "perf_counter", lambda: 0.)
    event = Event()

    def cancel_during_rollout(board, rng, check, mode):
        event.set()
        check()

    result = mcts.search(state, np.random.default_rng(404), cancelled=event, rollout_policy=cancel_during_rollout,
                         candidate_mode="radius_2")
    assert result.diagnostics["fallback"] and sum(result.diagnostics["visits"].values()) == 0
    with pytest.raises(mcts.Cancelled):
        mcts.search(state, np.random.default_rng(404), cancelled=event)


def test_demo_adapter_uses_formal_rules_and_keeps_historical_pool():
    assert RADIUS_UCT_NAME in DEMO_NAMES and RADIUS_UCT_NAME not in NAMES and "UCT MCTS" in DEMO_NAMES
    state = Board().snapshot()
    actual = choose(state, RADIUS_UCT_NAME, Config(seconds=None), 404, 0, simulations=8)
    rng = np.random.default_rng(np.random.SeedSequence(404, spawn_key=(0, 0, 0)))
    expected = decide_variant("C", state, rng, simulations=8)
    assert actual.action == expected.action == 112
    assert actual.diagnostics["visits"] == expected.diagnostics["visits"] == {112: 8}
    assert actual.diagnostics["q_values"] == expected.diagnostics["q_values"]
    with pytest.raises(mcts.Cancelled):
        event = Event()
        event.set()
        choose(state, RADIUS_UCT_NAME, Config(cancelled=event), 404, 0, simulations=8)


def test_game_checkpoint_survives_failure_and_resumes(tmp_path, caplog):
    db = sqlite3.connect(tmp_path / "checkpoint.sqlite3")
    db.execute("CREATE TABLE results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
    units = [("A-B", ("A-B",)), ("B-A", ("B-A",))]

    def fail_on_second(game):
        if game == "B-A":
            raise ValueError("simulated game failure")
        return {"game": game}

    try:
        with pytest.raises(ValueError):
            run_units(db, "game", units, fail_on_second)
        assert "simulated game failure" in caplog.text
    finally:
        db.close()

    def resume(game):
        assert game == "B-A"
        return {"game": game}

    db = sqlite3.connect(tmp_path / "checkpoint.sqlite3")
    try:
        assert run_units(db, "game", units, resume) == [{"game": "A-B"}, {"game": "B-A"}]
    finally:
        db.close()
