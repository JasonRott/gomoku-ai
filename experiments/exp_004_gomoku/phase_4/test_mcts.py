from threading import Event

import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.phase_4.mcts import Cancelled,search


def test_minimax_terminal_and_backup():
    b=Board(5)
    for a in (0,20,1,21,2,22,3,23):
        b.make(a)
    state=b.snapshot()
    def exact_value(s):
        if s.winner is not None:
            return s.winner*s.player
        child=Board.from_snapshot(s)
        values=[]
        for a in s.legal_actions():
            child.make(a)
            values.append(-exact_value(child.snapshot()))
            child.unmake()
        return max(values)
    direct=Board.from_snapshot(state)
    direct.make(4)
    assert exact_value(direct.snapshot())==-1
    d=search(state,np.random.default_rng(404),simulations=1,
             evaluator=lambda s,legal:([float(a==4) for a in legal],-.75))
    assert d.action==4 and d.diagnostics["q_values"][4]==1
    assert d.diagnostics["inference_calls"]==1 and b.snapshot()==state


def test_nonterminal_sign_seed_budget_and_cancellation():
    b=Board(3)
    state=b.snapshot()
    d=search(state,np.random.default_rng(1),simulations=1,
             evaluator=lambda s,legal:(np.full(len(legal),1/len(legal)),.5))
    assert d.diagnostics["q_values"][d.action]==-.5
    a,c=[search(state,np.random.default_rng(402),simulations=21) for _ in range(2)]
    assert a.action==c.action and a.diagnostics["visits"]==c.diagnostics["visits"]
    assert sum(a.diagnostics["visits"].values())==21 and b.snapshot()==state
    event=Event()
    event.set()
    with pytest.raises(Cancelled):
        search(state,np.random.default_rng(1),cancelled=event)
