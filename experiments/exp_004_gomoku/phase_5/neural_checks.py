from types import SimpleNamespace

import numpy as np
import torch

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.core.symmetry import mappings
from experiments.exp_004_gomoku.learning.checkpoints import load_model, save
from experiments.exp_004_gomoku.learning.storage import Position,Replay,augment,encode
from experiments.exp_004_gomoku.phase_5.az import Learner,policy_loss,predict,puct


def test_masked_policy_loss_and_labels(tmp_path):
    logits=torch.tensor([[0.,0.,100.]],requires_grad=True)
    loss=policy_loss(logits,torch.tensor([[True,True,False]]),torch.tensor([[1.,0.,0.]]))
    loss.backward()
    assert np.isfinite(float(loss.detach())) and logits.grad[0,2]==0
    cfg=SimpleNamespace(width=4,blocks=1,lr=.001,l2=.0001)
    rng=np.random.default_rng(405)
    device=torch.device("cpu")
    learner=Learner(cfg,device)
    board=Board()
    for a in (0,15,1,16,2,17,3,18):
        board.make(a)
    state=board.snapshot()
    pi0,value=predict(learner.model,state,state.legal_actions())
    assert len(pi0)==217 and abs(pi0.sum()-1)<1e-6 and -1<=value<=1
    d=puct(learner.model,state,rng,simulations=2)
    assert sum(d.diagnostics["visits"].values())==2
    board.make(4)
    pi=np.eye(1,225,4,dtype=np.float32)[0]
    sample=Position(encode(state),pi.tobytes(),board.reward(state.player))
    assert sample.outcome==1 and board.reward(board.player)==-1
    for i,g in enumerate(mappings(15)):
        mapped=augment(sample,i)
        assert np.frombuffer(mapped.policy,np.float32).argmax()==g[4]
    assert np.isfinite(learner.update([sample]))
    replay=Replay(4)
    replay.add(sample)
    save(tmp_path,"one","az",cfg,learner,replay,rng,{"updates":1})
    net,meta=load_model(tmp_path/"one.model.pt","az",device)
    assert meta["stats"]["updates"]==1
    assert all(torch.equal(a,b) for a,b in zip(net.parameters(),learner.model.parameters()))
    full=torch.load(tmp_path/"one.resume.pt",weights_only=False)
    assert full["replay"].items==[sample] and full["rng"]==rng.bit_generator.state
