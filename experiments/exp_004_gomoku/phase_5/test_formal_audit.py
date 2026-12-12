import numpy as np

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.phase_4c.cases import reference_wins
from experiments.exp_004_gomoku.phase_5.curriculum import canonical, held_out_keys, reconstruct, stage
from experiments.exp_004_gomoku.phase_5.formal_audit import Trace
from experiments.exp_004_gomoku.phase_5.formal_cases import complete_wins, fixed_cases, kind


def test_independent_window_counter_matches_both_references():
    for moves in fixed_cases().values():
        trace = Trace()
        board = Board()
        for move in moves:
            for side, wins in zip((board.player, -board.player), reference_wins(board), strict=True):
                assert set(wins) == set(trace.targets[side])
            trace.place(move)
            board.make(move)
        state = board.snapshot()
        assert complete_wins(state) == reference_wins(state)
        rng = np.random.default_rng(7744)
        while board.winner is None:
            move = int(rng.choice(board.legal_actions()))
            trace.place(move)
            board.make(move)
        assert trace.winner == board.winner


def test_draw_and_curriculum_boundaries():
    colors = [[], []]
    for r in range(15):
        for c in range(15):
            colors[(r+2*c)%4 >= 2].append(15*r+c)
    moves = [a for pair in zip(*colors) for a in pair]+colors[0][len(colors[1]):]
    trace = Trace()
    for a in moves:
        trace.place(a)
    assert len(moves) == 225 and trace.winner == 0
    assert [stage(i, 1000) for i in (0,299,300,599,600,999,1000,4999)] == list("AABBCCCC")


def test_new_tactical_cases_provably_outside_curriculum_prefix_length():
    cases = fixed_cases()
    assert len(cases) == 29
    for name, moves in cases.items():
        state = reconstruct(moves)
        if name.startswith("new_"):
            assert len(moves) in (26, 27)
            assert canonical(state) not in held_out_keys()
            assert kind(*complete_wins(state)) == ("quiet" if "distributed" in name else name.split("_")[-1]
                                                   if "multi" not in name else "multiple")
