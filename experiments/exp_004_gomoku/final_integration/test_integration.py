"""Independent checks for fair scheduling, frozen adapters and rating uncertainty."""

from dataclasses import replace

import numpy as np
import pytest

from ..core.board import Board
from ..phase_2.search import Config, POLICIES
from .ratings import deduplicate, fit, leaderboard
from .registry import Budget, REFERENCE, STRATEGIES, decide
from .tournament import audit, paired, play


def record(black,white,winner,seed,trajectory):
    return dict(black=black,white=white,winner=winner,seed=seed,opening=f"test{seed}",trajectory=trajectory)


def test_pairing_preserves_seat_swap_and_rules():
    assert paired("a","b",["same"],"Strong") == [
        ("Strong","same","a","b"),("Strong","same","b","a")]
    opening=dict(name="test",family="Empty",seed=550,moves=[])
    row=play("random","tactical",opening,"Fast","cpu")
    audit(row)
    assert not any(d["deadline"] for d in row["decisions"])
    assert len(row["decisions"]) == len(row["moves"])
    assert row["winner"] in (-1,0,1)


def test_classical_adapter_reuses_core_and_preserves_diagnostics():
    board=Board()
    for action in (112,96,97,81):
        board.make(action)
    state=board.snapshot()
    v=decide("ab",state,Budget(nodes=40,depth=4),np.random.default_rng(9))
    expected=POLICIES["Alpha-Beta"](state,state.legal_actions(),Config(nodes=40,depth=4,seconds=None),
                                  np.random.default_rng(9))
    assert v.action == expected.action
    assert v.diagnostics["nodes"] == expected.diagnostics["nodes"] == 40
    assert board.snapshot() == state


def test_bradley_terry_anchor_black_effect_and_duplicate_separation():
    sample=[]
    for i in range(20):
        sample.extend((record("strong",REFERENCE,1,i,f"{i}-b"),record(REFERENCE,"strong",-1,i,f"{i}-w")))
    sample.append(dict(sample[0],seed=70,opening="repeated"))
    assert len(deduplicate(sample)) == 40
    scores=fit(sample,REFERENCE)
    assert scores["strong"]>scores[REFERENCE]==1000
    strong,anchor=leaderboard(sample,REFERENCE,replications=40)
    assert (strong["raw_games"],strong["deduplicated"],strong["w"]) == (41,40,40)
    assert strong["uncertainty"] == "bootstrap degenerate"
    assert abs(strong["black_elo"]) < .01
    assert anchor["elo"] == 1000
    with pytest.raises(ValueError,match="connected"):
        fit([*sample,record("x","y",1,90,"isolated")],REFERENCE)


def test_portal_budget_rejects_unbounded_or_invalid_values():
    for field,value in (("seconds",float("inf")),("simulations",0),("nodes",True),("depth",226),("epsilon",1.01)):
        with pytest.raises(ValueError):
            replace(Budget(),**{field:value})
    assert STRATEGIES["latest-r2"].searches and not STRATEGIES["latest-tactical"].searches
