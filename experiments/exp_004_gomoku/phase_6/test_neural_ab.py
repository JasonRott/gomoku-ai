import numpy as np
import pytest

from ..phase_2.search import Config, WIN
from ..phase_5.curriculum import reconstruct
from .comparative import plan
from .neural_ab import AB_P, AB_PV, TACTICAL_AB, decide


def oracle(requests):
    return [(np.full(len(legal),1/len(legal)),.25) for _,legal in requests]


@pytest.mark.parametrize("policy",(AB_P,AB_PV,TACTICAL_AB))
@pytest.mark.parametrize("moves,exact",(([0,30,1,31,2,32,3,45],1),
                                        ([30,0,31,1,32,2,45,3],None),
                                        ([30,111,31,112,45,113,49,114],-1)))
def test_exact_root_skips_network(policy,moves,exact):
    def forbidden(_):
        pytest.fail("A direct exact tactical decision must skip neural inference")
    state=reconstruct(moves)
    result=decide(policy,state,Config(),np.random.default_rng(5),forbidden)
    assert result.action in ({4} if exact!=-1 else {110,115})
    assert result.diagnostics["evaluation"]==(WIN*exact if exact is not None else None)
    assert result.diagnostics["exact_tactical_decision"]
    assert result.diagnostics["nodes"]==0 and not result.diagnostics["fallback"]


def test_pv_negamax_perspective_and_exact_internal_leaves():
    cfg=Config(depth=1,nodes=None,seconds=None)
    rng=np.random.default_rng(6)
    d=decide(AB_PV,reconstruct([]),cfg,rng,oracle)
    assert d.action==112 and d.diagnostics["evaluation"]==-round((WIN-1)*.25)
    state=reconstruct([111,0,112,2,113,4])
    d=decide(AB_PV,state,cfg,rng,oracle)
    assert d.action in {110,114}
    assert d.diagnostics["evaluation"]==WIN and d.diagnostics["exact_leaves"]>0
    assert state==reconstruct([111,0,112,2,113,4])


def test_comparative_plan_pairs_every_selected_opening():
    for neural in (False,True):
        _,_,suites=plan(neural)
        for block in suites:
            for lane,a,b,opening,seed,swap in block:
                assert (lane,a,b,opening,seed,not swap) in block
