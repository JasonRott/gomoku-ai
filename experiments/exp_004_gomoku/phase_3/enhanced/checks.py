from types import SimpleNamespace

import numpy as np
import torch

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.learning.neural import Network
from experiments.exp_004_gomoku.learning.storage import Replay
from experiments.exp_004_gomoku.phase_3.ddqn import Learner, targets
from experiments.exp_004_gomoku.phase_3.enhanced.behavior import History,classical,probabilities,schedules,softmax,stage
from experiments.exp_004_gomoku.phase_3.enhanced import train
from experiments.exp_004_gomoku.phase_3.enhanced.evaluate import openings, tactical_positions, run as evaluate
from experiments.exp_004_gomoku.phase_3.enhanced.train import Enhanced, Features
from experiments.exp_004_gomoku.phase_3.ddqn import policy
from experiments.exp_004_gomoku.learning.checkpoints import load_model
from experiments.exp_004_gomoku.phase_2.search import Config
from experiments.exp_004_gomoku.phase_6.policies import decide


def test_global_head_gradient_and_legacy():
    torch.manual_seed(3)
    model=Network("ddqn",4,0,global_context=True)
    assert model.actions[0].in_channels==12
    x=torch.ones(1,2,15,15,requires_grad=True)
    q=model(x)
    assert q.shape==(1,225)
    q[0,0].backward()
    assert x.grad[0,:,14,14].abs().sum()>0
    assert isinstance(model.actions[1],torch.nn.ReLU)
    assert Network("az",4,0)(x)[1].shape==(1,)
    assert Network("ddqn",4,0)(x).shape==(1,225)


def test_target_clipping_selection_and_done():
    q=lambda x:torch.tensor([[2.,5.,99.],[2.,5.,99.]])[:len(x)]
    other=lambda x:torch.tensor([[-9.,3.,77.],[-9.,-4.,77.]])[:len(x)]
    y=targets(q,other,torch.ones(3,1),torch.tensor([[True,True,False]]*3),
              torch.tensor([0.,0.,1.]),torch.tensor([False,False,True]),clip=True)
    torch.testing.assert_close(y,torch.tensor([-1.,1.,1.]))


def test_schedule_and_tactics():
    assert [stage(n) for n in (99999,100000,299999,300000)]==["A","B","B","C"]
    assert schedules(0)==(1,.75) and schedules(600000)==(.05,0)
    np.testing.assert_allclose(probabilities(300000,False),[.05,.10,.15,.05,0,.65])
    np.testing.assert_allclose(probabilities(100000,True),[.05,.20,.40,.10,.05,.20])
    p=softmax([10000,10050],50)
    np.testing.assert_allclose(p,softmax([0,50],50))
    rng=np.random.default_rng(1)
    assert abs(rng.choice(2,size=10000,p=p).mean()-p[1])<.02
    for moves in ([0,30,1,31,2,32,3,45],[30,0,31,1,32,2,45,3]):
        b=Board()
        for a in moves:
            b.make(a)
        for name in ("Tactical","Pattern","Alpha-Beta"):
            assert classical(name,b.snapshot(),rng,50)==4


def test_history_rng_resume_and_both_roles():
    cfg=SimpleNamespace(width=4,blocks=0,lr=.0001,target_every=1000,warmup=5000,
                        batch=256,update_every=4,global_context=True)
    learner=Learner(cfg,torch.device("cpu"))
    history=History()
    for n in range(1,8):
        history.capture(n*50000,learner.model)
    assert [n for n,_ in history.snapshots]==[50000*n for n in range(2,8)]
    f=Features(opponents=False,guidance=False)
    engine=Enhanced(learner,f,404)
    replay=Replay(500)
    stats={"transitions":0}
    engine.episode(replay,stats)
    assert len(replay.items)==stats["transitions"]==sum(engine.behavior.values())
    assert replay.items[-1].done and all(not t.done for t in replay.items[:-1])
    for a,b in zip(replay.items,replay.items[1:]):
        assert a.next_board==b.board
    clone=Enhanced(learner,f,7)
    clone.restore(engine.state_dict())
    a,b=Replay(500),Replay(500)
    engine.episode(a,stats.copy())
    clone.episode(b,stats.copy())
    assert a.items==b.items


def test_checkpoint_split_and_demo_adapter(tmp_path,monkeypatch):
    monkeypatch.setattr(train,"DEFAULTS",dict(train.DEFAULTS,width=4,blocks=0,warmup=4,
                        batch=4,capacity=100,target_every=4))
    device=torch.device("cpu")
    features=Features(opponents=False,guidance=False)
    split,full=tmp_path/"split",tmp_path/"full"
    n=train.run("enhanced",split,1,device,features=features)["transitions"]
    train.run("enhanced",split,n+1,device,split/"latest.resume.pt")
    train.run("enhanced",full,n+1,device,features=features)
    a,b=(torch.load(p/"latest.resume.pt",weights_only=False) for p in (split,full))
    for key in ("games","transitions","updates","loss"):
        assert a["metadata"]["stats"][key]==b["metadata"]["stats"][key]
    assert a["replay"].items==b["replay"].items
    assert a["extension"]["enhanced"]["streams"]==b["extension"]["enhanced"]["streams"]
    for section in ("model","target"):
        for k,v in a[section].items():
            torch.testing.assert_close(v,b[section][k],rtol=0,atol=0)
    path=split/"latest.model.pt"
    net,_=load_model(path,"ddqn",device)
    state=Board().snapshot()
    direct=policy(net,state,state.legal_actions(),np.random.default_rng(3))
    demo=decide("DDQN",state,Config(),np.random.default_rng(3),device="cpu",ddqn_path=path)
    assert demo.action==direct.action
    assert demo.diagnostics["q_values"]==direct.diagnostics["q_values"]


def test_comparison_exports(tmp_path,monkeypatch):
    from experiments.exp_004_gomoku.phase_3.enhanced import evaluate as comparison

    assert openings(406,2)==openings(406,2)
    assert len(list(tactical_positions()))==8
    monkeypatch.setattr(train,"DEFAULTS",dict(train.DEFAULTS,width=4,blocks=0))
    device=torch.device("cpu")
    a,b=tmp_path/"a",tmp_path/"b"
    # Use an almost full legal board to exercise every export with a tiny budget.
    from experiments.exp_004_gomoku.phase_6.evaluate import opening
    start=[move for move,_,_ in opening(np.random.default_rng(1),True).history]
    monkeypatch.setattr(comparison,"openings",lambda seed,pairs:[
        (family,0,start) for family in ("empty","concentrated","uniform")])
    train.run("enhanced",a,1,device,features=Features(global_context=False,opponents=False,guidance=False))
    train.run("enhanced",b,1,device,features=Features(opponents=False,guidance=False))
    output=tmp_path/"evaluation"
    rows=evaluate(a,b,output,device,pairs=1)
    assert len(rows)==60
    assert {"wdl.csv","head_to_head.csv","learning_curves.png","complete.json","summary.md"}<={
        path.name for path in output.iterdir()}
