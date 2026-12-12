"""Focused checks for stochastic substitutions and paired-seed inference."""

import numpy as np
import pytest

from ..core.policy import Decision
from ..final_integration.registry import Budget, decide
from ..phase_5.curriculum import reconstruct
from .benchmark import choose_opening, external_stats
from .reporting import independent_games, ratings, summarize_moves


def test_restricted_sampling_and_guard():
    rng=np.random.default_rng(147)
    empty=reconstruct([])
    result=Decision(0,dict(q_values={0:1.,1:.99,2:.1}))
    trials=[choose_opening("latest-raw",empty,result,rng,6,2,0) for _ in range(30)]
    assert {x[0] for x in trials}=={0,1}
    assert all(x[2]==(0,1) for x in trials)
    assert choose_opening("random",empty,Decision(0),rng,6,2,0)[0]==112
    tactics=reconstruct([105,0,106,2,107,4,108])
    assert choose_opening("latest-raw",tactics,result,rng,9,2,7)==(0,"tactic_guard",(),None)
    assert choose_opening("latest-raw",empty,result,rng,6,2,6)[0]==0


def test_repeated_seed_pairs_and_identical_sampled_trajectories():
    rows=[dict(cohort="Native",black="ab",white="pattern",seed=i,trajectory="same",winner=1)
          for i in range(3)]
    assert len(independent_games(rows))==1
    assert len(independent_games([dict(r,black="latest-p0") for r in rows]))==3
    sampled=[dict(r,cohort="Stochastic",black="latest-raw",white="ddqn-enhanced") for r in rows]
    assert len(independent_games(sampled))==3
    assert len(independent_games([dict(r,black="random") for r in rows]))==3
    result=list(ratings(sampled,replications=40))
    assert all(r["separation"] for r in result)
    assert all(r["elo_lo"] is None for r in result)
    assert next(r for r in result if r["strategy"]=="ddqn-enhanced")["elo"]==1000


def test_external_summary_and_wall_only_guard():
    assert external_stats(["MESSAGE Speed 12K | Depth 11-19 | Eval +M13 | Node 10K | Time 78ms"])==(11,19,10000,78,True)
    assert external_stats(["MESSAGE opening"])==(None,None,None,None,False)
    with pytest.raises(ValueError,match="Wall-only"):
        decide("ab",reconstruct([]),Budget(seconds=3.,nodes=5),np.random.default_rng(1),wall_only=True)


def test_direct_moves_are_excluded_from_search_latency():
    games=[dict(game="test",cohort="Native")]
    shared=dict(game="test",policy="latest-p0",nodes="",deadline="3",fallback="False",
                native_action="112",action="112")
    decisions=[dict(shared,seconds=".001",simulations="0",direct="True",overrun="0",stop="win",neural_evals="0"),
               dict(shared,seconds="3.01",simulations="4000",direct="False",overrun=".01",stop="deadline",neural_evals="450")]
    summary,=summarize_moves(games,decisions)
    assert summary["searched_moves"]==summary["exact_tactical_moves"]==1
    assert summary["deadline_overruns"]==1
    assert summary["search_only_median_s"]==3.01
