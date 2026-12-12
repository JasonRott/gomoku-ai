from threading import Event

import numpy as np
import pytest

from experiments.exp_004_gomoku.phase_2.search import Config
from experiments.exp_004_gomoku.phase_6.evaluate import opening,ratings
from experiments.exp_004_gomoku.phase_6.policies import decide


def test_opening_rating_missing_models():
    b=opening(np.random.default_rng(406),True)
    assert len(b.history)==220 and b.winner is None
    rows=[dict(black="a",white="b",winner=1),dict(black="b",white="a",winner=-1)]
    result=ratings(("a","b"),rows)
    assert result["a"]>result["b"] and sum(result.values())==pytest.approx(2000)
    with pytest.raises(ValueError,match="checkpoint"):
        decide("DDQN",b.snapshot(),Config(),np.random.default_rng(1))
    for name in ("Tactical","Alpha-Beta","UCT MCTS"):
        d=decide(name,b.snapshot(),Config(cancelled=Event()),np.random.default_rng(1),simulations=2)
        assert d.action in b.legal_actions()
