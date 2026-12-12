import numpy as np
import pytest
import torch
from threading import Event

from ..core.board import Board
from ..phase_5.batched import Node, SearchSession, drive, enhanced_candidates, puct_requests, root_geometry, radius_masks
from ..phase_5.curriculum import reconstruct
from .evaluator import DDQNInference, ddqn_outputs
from .games import prefix_probe


def inference(requests):
    return [(np.ones(len(moves))/len(moves),-.25) for _,moves in requests]


def search(state, session=None, *, evaluator=inference, **kwargs):
    return drive(puct_requests(state,np.random.default_rng(981),enhanced=True,
                              session=session,binding=session.binding if session is not None else None,
                              session_evaluator=evaluator,**kwargs),evaluator)


def test_unclipped_prior_and_full_legal_value():
    q=np.array([20000.,20001.,-100.,2e6])
    prior,value,initial=ddqn_outputs(q,[0,1],[0,1,2],.2,seed_q=True)
    assert np.isclose(prior.sum(),1) and prior[0]<prior[1] and value==1
    assert np.array_equal(initial,[1.,1.])
    _,value=ddqn_outputs(np.array([-.9,-.8,-.2,1e9]),[0,1],[0,1,2],.1)
    assert value==-.2
    with pytest.raises(ValueError):
        ddqn_outputs(q,[0,1],[0,1,2],0.)


def test_ddqn_batch_matches_independent_relative_board_encoding():
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias=torch.nn.Parameter(torch.zeros(1))

        def forward(self,x):
            return torch.arange(225,device=x.device)/1000 + (x[:,0,7,7]-x[:,1,7,7])[:,None]*.4 + self.bias

    evaluate=DDQNInference(Network(),"DDQN-PVQ")
    states=[reconstruct([112]),reconstruct([112,16])]
    requests=[(s,(16,113) if i==0 else (113,114)) for i,s in enumerate(states)]
    result=evaluate(requests)
    assert result[0][1]<0<result[1][1]
    for chunk,one in zip(result,requests,strict=True):
        actual,=evaluate([one])
        assert all(np.allclose(a,b) for a,b in zip(chunk,actual,strict=True))


def test_negamax_and_pseudocount_stay_out_of_actual_visits():
    state=reconstruct([])
    def seeded(requests):
        return [(np.ones(len(actions))/len(actions),.25,np.full(len(actions),.75)) for _,actions in requests]
    d=search(state,simulations=1,evaluator=seeded)
    assert d.diagnostics["simulations"]==1
    assert d.diagnostics["visits"]=={112:1} and d.diagnostics["q_values"]=={112:.25}
    d=search(state,simulations=1)
    assert d.diagnostics["q_values"]=={112:.25}
    node=Node.from_prior(np.array([7]),np.array([1.]),reusable=True)
    node.visits[0]=.125
    node.total[0]=-.0625
    assert node.q()[0]==-.5


def test_fresh_telemetry_keeps_default_selection():
    state=reconstruct([112,113,114,97])
    a=search(state,simulations=128)
    b=search(state,simulations=128,telemetry=True)
    assert a.action==b.action
    for field in ("visits","q_values","probabilities","simulations"):
        assert a.diagnostics[field]==b.diagnostics[field]


def test_reroot_and_isolation():
    before=reconstruct([112])
    token=object()
    session=SearchSession(before,token,evaluator=inference)
    d=search(before,session,simulations=8)
    state=reconstruct([112,d.action])
    with pytest.raises(ValueError):
        session.advance(d.action,before)
    session.advance(d.action,state)
    assert session.state==state and session.root is not None
    assert session.root.evaluation==-.25
    board=Board.from_snapshot(state)
    tactics=enhanced_candidates(board,root_geometry(state,radius_masks(state.size)))
    assert tuple(session.root.legal)==tactics.actions
    with pytest.raises(ValueError):
        drive(puct_requests(state,np.random.default_rng(1),enhanced=True,session=session,binding=object(),
                            session_evaluator=inference),inference)
    def new_model(requests):
        return inference(requests)
    with pytest.raises(ValueError):
        search(state,session,evaluator=new_model)
    with pytest.raises(ValueError):
        search(state,session,c=1.2)
    outside=next(a for a in state.legal_actions() if a not in session.root.legal)
    session.advance(outside,reconstruct([112,d.action,outside]))
    assert session.root is None


def test_noise_comes_from_cached_base_on_every_search():
    state=reconstruct([112])
    session=SearchSession(state,object(),evaluator=inference)
    for seed in (7,8):
        expected=np.random.default_rng(seed)
        d=drive(puct_requests(state,np.random.default_rng(seed),simulations=4,enhanced=True,noise=True,
                              session=session,binding=session.binding,session_evaluator=inference),inference)
        base=np.array(list(d.diagnostics["base_probabilities"].values()))
        compared=np.array(list(d.diagnostics["probabilities"].values()))
        assert np.allclose(base,np.ones(len(base))/len(base))
        assert np.allclose(compared,.75*base+.25*expected.dirichlet(np.full(len(base),.03)))
        assert np.array_equal(session.root.prior,base)


def test_historical_dominance_and_actual_fresh_count():
    state=reconstruct([111,0,112,2,113,4])
    s=Board.from_snapshot(state)
    geom=root_geometry(state,radius_masks(state.size))
    tactics=enhanced_candidates(s,geom)
    legal=np.array(tactics.actions)
    old=next(a for a in legal if a not in (110,114))
    def run(discount):
        session=SearchSession(state,object(),evaluator=inference,discount=discount)
        root=Node.from_prior(legal,(legal==110).astype(float),reusable=True)
        root.geometry,root.tactics=geom,tactics
        root.visits[legal==old]=100000.
        root.total[legal==old]=-50000.
        session.root=root
        return search(state,session,simulations=128)
    full,adapted=run(False),run(True)
    assert full.action==old and adapted.action==110
    diag=adapted.diagnostics
    assert diag["effective_inherited"]==32 and diag["inherited_fraction"]==.2
    assert all(isinstance(v,int) for v in diag["fresh_visits"].values()) and sum(diag["fresh_visits"].values())==128
    assert diag["history_conflict"] and diag["fresh_action"]==110


def test_discount_scales_entire_subtree_and_preserves_seed_and_cached_proof():
    state=reconstruct([])
    session=SearchSession(state,object(),evaluator=inference,discount=True)
    root=Node.from_prior(np.array([112]),np.array([1.]),reusable=True,initial_q=np.array([.4]))
    child=Node.from_prior(np.array([113]),np.array([1.]),reusable=True)
    child.exact=-1
    root.children[0]=child
    root.visits[0],root.total[0]=64,16
    child.visits[0],child.total[0]=4,-3
    session.root=root
    _,old,rho=session.inherit(32)
    assert old==64 and rho==.125 and root.visits[0]==8 and root.total[0]==2
    assert child.visits[0]==.5 and child.total[0]==-.375 and child.exact==-1
    assert root.initial_q[0]==.4 and child.q()[0]==-.75


def test_early_cutoff_reports_actual_historical_fraction():
    state=reconstruct([112])
    cancel=Event()

    def evaluator(requests):
        cancel.set()
        return inference(requests)

    cached=SearchSession(state,object(),evaluator=evaluator,discount=True)
    geom=root_geometry(state,radius_masks(state.size))
    tactic=enhanced_candidates(Board.from_snapshot(state),geom)
    cached.root=Node.from_prior(np.asarray(tactic.actions),np.ones(len(tactic.actions))/len(tactic.actions),reusable=True)
    cached.root.geometry,cached.root.tactics=geom,tactic
    cached.root.visits[0],cached.root.total[0]=100,-20
    result=search(state,cached,evaluator=evaluator,simulations=128,cancelled=cancel)
    assert result.diagnostics["simulations"]==1
    assert result.diagnostics["inherited_fraction"]==pytest.approx(32/33)


def test_forced_presearch_keeps_required_move_and_charges_budget():
    _,probe=prefix_probe({"stub":inference},"stub",[112,97,128,96])
    assert probe["forced_action"]==4 and probe["forced_simulations"]==0
    assert probe["opponent_node_simulations"]==128 and probe["hit"] and not probe["unexplored_hit"]
