import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board, full_scan, wins_at
from experiments.exp_004_gomoku.core.symmetry import inverse, mappings, transform


@pytest.mark.parametrize("start,delta",[(0,1),(0,15),(0,16),(14,14)])
def test_five_and_overline(start,delta):
    for length in (5,6):
        cells=[0]*225
        for i in range(length):
            cells[start+i*delta]=1
        assert wins_at(cells,15,start,1)
        assert full_scan(cells,15)==1
    cells=[0]*225
    cells[13:18]=[1]*5
    assert full_scan(cells,15) is None


def test_illegal_draw_and_undo():
    b=Board(2)
    before=b.snapshot()
    for action in (0,3,1,2):
        b.make(action)
    assert b.winner==0 and not b.legal_actions() and b.reward(1)==0
    with pytest.raises(ValueError):
        b.make(2)
    for _ in range(4):
        b.unmake()
    assert b.snapshot()==before and b.hash==0 and not b.history
    b.make(1)
    for illegal in (1,-1,4,True):
        with pytest.raises(ValueError):
            b.make(illegal)


def test_random_crosschecks_and_symmetries():
    rng=np.random.default_rng(404)
    for size in (5,15):
        for _ in range(8):
            b=Board(size)
            stack=[]
            while b.winner is None:
                stack.append((b.snapshot(),b.hash))
                b.make(rng.choice(b.legal_actions()))
                assert b.winner==full_scan(b.cells,size) and b.hash==b.recompute_hash()
            assert b.reward(1)==-b.reward(-1)
            for state,hash_value in reversed(stack):
                b.unmake()
                assert b.snapshot()==state and b.hash==b.recompute_hash()==hash_value
            b.make(0)
            snap=b.snapshot()
            planes,mask=snap.encode()
            assert planes[1,0,0]==1 and not mask[0]
            b.make(1)
            assert snap.cells[1]==0
            assert len(set(mappings(size)))==8
            for g in mappings(size):
                assert transform(transform(snap.cells,g),inverse(g))==snap.cells
                assert {g[a] for a in snap.legal_actions()}=={a for a,m in enumerate(transform(mask,g)) if m}
