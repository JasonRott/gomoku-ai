from types import SimpleNamespace

import pytest

from experiments.exp_004_gomoku.demo.web.live_panel import game_evolution, recommendations


def test_missing_plies_remain_null_with_visual_bridges_only_between_observations():
    frames = [
        dict(position=(112,), player=-1, recommended=(113,), q=((113,.6),)),
        dict(position=(112,113), player=1, recommended=(), q=()),
        dict(position=(112,113,114), player=-1, recommended=(), q=(), exact=-1),
        dict(position=(112,113,114,115), player=1, recommended=(), q=(), exact=1),
    ]
    black,draw,white = game_evolution(frames,6)
    assert [x for x,y in black["data"]]==list(range(7))
    assert [y for x,y in black["data"] if x in (0,2,5,6)]==[None]*4
    assert black["data"][1][1]==pytest.approx(20,abs=.01)
    assert black["data"][3:5]==[[3,100],[4,100]]
    assert white["data"][1][1]==pytest.approx(80,abs=.01)
    assert draw["markLine"]["lineStyle"]["type"]=="dashed"
    for curve in (black,draw,white):
        assert not curve["connectNulls"]
        assert [[a["coord"][0],b["coord"][0]] for a,b in curve["markLine"]["data"]]==[[1,3]]


def test_recommendation_side_and_quality_filters_do_not_modify_snapshot():
    root = SimpleNamespace(player=1,recommended=(20,21,22),exact=None,simulations=120,position=(112,),opening_only=False,
                           visits=((20,100),(21,11),(22,9)),q=((20,.4),(21,.25),(22,.39)))
    assert recommendations(root)==(20,21)
    assert recommendations(root,"-1")==()
    assert recommendations(root,"1")== (20,21)
    root.q = ((20,.4),(21,.1),(22,.39))
    assert recommendations(root)==(20,)
    assert root.recommended==(20,21,22)
    root.exact=1
    assert recommendations(root,"1")== (20,)
