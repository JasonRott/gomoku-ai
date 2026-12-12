import numpy as np
import torch

from ..core.board import Board
from ..learning.neural import Network
from ..learning.storage import Replay, Transition, encode, permutation
from ..phase_3.ddqn import targets
from ..phase_5.batched import drive, puct_requests
from ..phase_5.curriculum import canonical, reconstruct
from .learning import Learner, Sample, label, policy_loss, transform, update_credit
from .play import held_out, opening, worker
from .training import Settings, make_streams, states


def test_ddqn_legal_selection_negamax_clips_nonterminal_and_keeps_reward():
    online=lambda x:torch.tensor([[90.,1.,3.]]).repeat(len(x),1)
    target=lambda x:torch.tensor([[10.,.9,5.]]).repeat(len(x),1)
    mask=torch.tensor([[False,True,True],[False,False,False],[False,True,False]])
    result=targets(online,target,torch.zeros((3,1)),mask,torch.tensor([0.,1.,0.]),
                   torch.tensor([False,True,False]),clip=True)
    torch.testing.assert_close(result,torch.tensor([-1.,1.,-.9]))


def test_exact_defense_cross_entropy_has_gradient_and_invalid_is_zero():
    q=torch.zeros((2,4),requires_grad=True)
    mask=torch.tensor([[True,True,False,True],[False,False,False,False]])
    pi=torch.tensor([[0.,1.,0.,0.],[0.,0.,0.,0.]])
    valid=mask.any(1)
    loss=policy_loss(q,mask,pi,valid)
    torch.testing.assert_close(loss,torch.log(torch.tensor(3.)))
    loss.backward()
    assert q.grad[0,1]<0 and q.grad[0,0]>0 and q.grad[0,2]==0 and not q.grad[1].any()
    assert policy_loss(q,torch.zeros_like(mask),torch.zeros_like(pi),~valid & valid)==0


def test_policy_source_contract():
    diag=dict(candidates=(7,8),simulations=8,visits={7:2,8:6})
    assert label(diag,(2,7,8),True)[2]=="no_evidence"
    diag["nonzero_returns"]=1
    assert label(diag,(2,7,8),True)==(bytes((7,8)),((7,.25),(8,.75)),"search_evidence")
    assert label(diag,(2,7,8),False)==(b"",(),"external_td")
    assert label(dict(root_tactic="immediate_win",candidates=(7,8)),(2,7,8),False)==(
        bytes((2,7,8)),((7,.5),(8,.5)),"immediate_win")
    assert label(dict(root_tactic="unique_defense",candidates=(8,)),(2,7,8),True)==(
        bytes((2,7,8)),((8,1.),),"unique_defense")
    assert label(dict(root_tactic="multiple_threats",candidates=(7,8)),(2,7,8),True)==(b"",(),"multiple_threats")


def test_search_gate_counts_only_observed_proven_nonzero_returns():
    def flat(requests):
        return [(np.full(len(a),1/len(a)),0.) for _,a in requests]
    d=drive(puct_requests(reconstruct([]),np.random.default_rng(7),simulations=1,enhanced=True,
                          collect_evidence=True),flat)
    assert d.diagnostics["nonzero_returns"]==0
    board=reconstruct([111,0,112,2,113,4])
    def aimed(requests):
        return [(np.asarray([float(a==110) for a in legal]) if state==board else
                 np.full(len(legal),1/len(legal)),0.) for state,legal in requests]
    d=drive(puct_requests(board,np.random.default_rng(7),simulations=4,enhanced=True,
                          collect_evidence=True,noise=False),aimed)
    assert d.action==110 and d.diagnostics["nonzero_returns"]==4
    assert d.diagnostics["base_probabilities"][110]==1.


def test_d4_transforms_current_next_action_and_policy_together():
    board=Board.from_snapshot(reconstruct([112,97]))
    state=board.snapshot()
    board.make(113)
    t=Transition(encode(state),113,0,encode(board.snapshot()),False)
    source=Sample(t,bytes((113,114,115)),((113,.75),(114,.25)))
    for i in range(8):
        mapped,reverse=permutation(15,i)
        new=transform(source,i)
        assert new.transition.action==mapped[113]
        assert new.candidates==bytes(mapped[a] for a in source.candidates)
        assert new.weights==tuple((mapped[a],value) for a,value in source.weights)
        for k in ("board","next_board"):
            assert getattr(new.transition,k)==np.frombuffer(getattr(t,k),np.int8)[reverse].tobytes()


def test_replay_credit_and_target_sync():
    assert update_credit(0,4998,5000,0)==(0,0)
    assert update_credit(4998,5005,5000,0)==(1,1)
    assert update_credit(5005,5008,5000,1)==(1,0)
    m=Network("ddqn",width=4,blocks=1,global_context=True)
    learner=Learner(m,Settings(1,target_every=2))
    replay=Replay(2)
    for a in (6,7,8):
        replay.add(Sample(Transition(bytes(225),a,1,bytes(225),True)))
    assert set(s.transition.action for s in replay.items)=={7,8}
    target=next(learner.target.parameters()).clone()
    learner.update(replay.items)
    torch.testing.assert_close(next(learner.target.parameters()),target)
    learner.update(replay.items)
    for a,b in zip(learner.model.parameters(),learner.target.parameters(),strict=True):
        torch.testing.assert_close(a,b)


def test_independent_stream_resume_and_opening_policy():
    rngs=make_streams(77)
    checkpoint=states(rngs)
    expected=[opening(rngs["opening"],bool(i%2)) for i in range(20)]
    resumed=make_streams(77,checkpoint)
    assert expected==[opening(resumed["opening"],bool(i%2)) for i in range(20)]
    for item in expected:
        if item.moves:
            assert 6<=len(item.moves)<=12 and canonical(reconstruct(item.moves)) not in held_out()
