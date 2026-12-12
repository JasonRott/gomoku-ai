from queue import SimpleQueue
from threading import Event

import pytest

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.demo.session import batch, choose, replay
from experiments.exp_004_gomoku.phase_2.search import Config


def test_replay_rng_and_batch():
    record=dict(schema=1,size=15,seed=404,moves=[112,113,97])
    b=replay(record)
    s=b.snapshot()
    assert s.player==-1 and s.cells[113]==-1
    assert choose(s,"Random",Config(),404,3)==choose(s,"Random",Config(),404,3)
    assert b.snapshot()==s
    with pytest.raises(ValueError):
        replay(dict(record,moves=[112,112]))
    with pytest.raises(ValueError):
        replay(dict(record,moves=[0,15,1,16,2,17,3,18,4,19]))
    config=Config(cancelled=Event())
    results=batch({1:"Random",-1:"Random"},config,404,2,SimpleQueue())
    assert sum(results.values())==2
    assert batch({1:"Random",-1:"Random"},config,404,2,SimpleQueue())==results
    config.cancelled.set()
    assert sum(batch({1:"Random",-1:"Random"},config,404,2,SimpleQueue()).values())==0
