from types import SimpleNamespace

import numpy as np
import torch

from experiments.exp_004_gomoku.learning.neural import Network
from experiments.exp_004_gomoku.learning.storage import Transition, Replay, augment, encode
from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.core.symmetry import mappings
from experiments.exp_004_gomoku.phase_3.ddqn import Learner, targets


def test_double_selection_negative_and_terminal():
    online=lambda x:torch.tensor([[1.,3.,99.]])
    target=lambda x:torch.tensor([[8.,2.,9.]])
    mask=torch.tensor([[True,True,False],[False,False,False]])
    value=targets(online,target,torch.zeros(2,2,3,3),mask,torch.tensor([0.,1.]),torch.tensor([False,True]))
    torch.testing.assert_close(value,torch.tensor([-2.,1.]))


def test_gradient_target_and_d4():
    b=Board()
    s=b.snapshot()
    b.make(7)
    first=Transition(encode(s),7,0,encode(b.snapshot()),False)
    for i,g in enumerate(mappings(15)):
        mapped=augment(first,i)
        assert mapped.action==g[7]
        assert np.frombuffer(mapped.next_board,np.int8)[g[7]]==-1
        assert np.frombuffer(mapped.board,np.int8)[g[7]]==0
    b.make(8)
    assert sum(x!=0 for x in np.frombuffer(first.next_board,np.int8))==1
    replay=Replay(1)
    replay.add(first)
    replay.add(first)
    assert len(replay.items)==1
    cfg=SimpleNamespace(width=4,blocks=1,lr=.001,target_every=2)
    l=Learner(cfg,torch.device("cpu"))
    assert Network("ddqn",4,1)(torch.zeros(2,2,15,15)).shape==(2,225)
    old=[x.clone() for x in l.target.parameters()]
    assert np.isfinite(l.update([first]))
    assert all(torch.equal(x,y) for x,y in zip(old,l.target.parameters()))
    l.update([first])
    assert all(torch.equal(x,y) for x,y in zip(l.model.parameters(),l.target.parameters()))
