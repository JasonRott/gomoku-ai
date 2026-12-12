from threading import Event

import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board, Snapshot
from experiments.exp_004_gomoku.phase_2.patterns import analyze_line, profile, summarize
from experiments.exp_004_gomoku.phase_2.search import Config, Search, WIN, alpha_beta, estimate, profiles, tactical


@pytest.mark.parametrize("text,kind,n",[
    (".XXXX.","open_four",2),("OXXXX.","closed_four",1),
    (".XX.XX.","broken_four_open",1),("OXX.XX.","broken_four_closed",1),
    ("..XXX..","straight_three",2),(".X.XX.","broken_three",1),(".XX..","open_two",2),
    ("XXXXXX","five",0)])
def test_pattern(text,kind,n):
    threats=analyze_line(tuple({".":0,"X":1,"O":-1}[c] for c in text))
    assert len([t for t in threats if t.kind==kind])==1
    assert len(next(t for t in threats if t.kind==kind).points)==n


def test_fake_three_and_overlap():
    assert all("three" not in t.kind for t in analyze_line((-1,1,1,1,0,0)))
    assert all("three" not in t.kind for t in analyze_line((1,1,1,0,0,0)))
    assert sum("four" in t.kind for t in analyze_line((1,1,1,0,1,1,1)))==1


@pytest.mark.parametrize("left,base,name",[(False,False,"double_three"),(True,False,"four_three"),(True,True,"double_four")])
def test_interactions(left,base,name):
    b=Board(15)
    for i in (5,6,7,8) if left else (6,7,8):
        b.cells[7*15+i]=1
    for i in (5,6,7,8) if base else (6,7,8):
        b.cells[i*15+7]=1
    assert summarize(profile(b.cells,15,1))[name]==1


def test_tactics_and_interrupt():
    b=Board(15)
    for i in range(4):
        b.make(i)
        b.make(30+i)
    s=b.snapshot()
    cfg=Config(radius=0,nodes=0)
    assert tactical(s,s.legal_actions(),cfg,None).action==4
    result=alpha_beta(s,s.legal_actions(),cfg,None)
    assert result.action==4 and result.diagnostics["fallback"]
    b.unmake()
    s=b.snapshot()
    assert tactical(s,s.legal_actions(),cfg,None).action==4
    event=Event()
    event.set()
    assert alpha_beta(s,s.legal_actions(),Config(cancelled=event),None).diagnostics["fallback"]


def plain(board,depth):
    if board.winner is not None:
        return WIN*board.reward(board.player)
    if depth==0:
        return estimate(*profiles(board),dict(Config().weights))
    scores=[]
    for a in board.legal_actions():
        board.make(a)
        scores.append(-plain(board,depth-1))
        board.unmake()
    return max(scores)


def test_full_search_values_and_restore():
    b=Board(5)
    for a in (0,20,1,21,2,22,3,23):
        b.make(a)
    state,hash_value,hist=b.snapshot(),b.hash,b.history.copy()
    expected=plain(b,2)
    for capacity in (0,128):
        search=Search(Config(full=True,nodes=None,seconds=None,tt_size=capacity))
        assert search.negamax(b,2,-WIN-1,WIN+1)[0]==expected==WIN
        assert b.snapshot()==state and b.hash==hash_value and b.history==hist
    # Depth 4 transpositions on a smaller board, plus a forced interruption.
    b=Board(3)
    before=b.snapshot()
    baseline=plain(b,4)
    search=Search(Config(full=True,nodes=None,seconds=None))
    assert search.negamax(b,4,-WIN-1,WIN+1)[0]==baseline
    assert search.tt_hits>0
    from experiments.exp_004_gomoku.phase_2.search import Interrupted
    with pytest.raises(Interrupted):
        Search(Config(nodes=2,seconds=None)).negamax(b,4,-WIN-1,WIN+1)
    assert b.snapshot()==before and b.hash==0 and not b.history
