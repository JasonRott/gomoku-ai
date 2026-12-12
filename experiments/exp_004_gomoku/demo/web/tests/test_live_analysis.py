from dataclasses import asdict, FrozenInstanceError
from math import exp
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np
import pytest

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.core.policy import Decision
from experiments.exp_004_gomoku.demo.web.budgets import FIXED_PRESETS, limits, status, timed
from experiments.exp_004_gomoku.demo.web.game import Game, Settings
from experiments.exp_004_gomoku.demo.web.live import AUTO_PREVIEW_SECONDS, LiveAnalysis, POLICY, snapshot, validate_history
from experiments.exp_004_gomoku.demo.web import live as live_module
from experiments.exp_004_gomoku.demo.web.probabilities import estimate
from experiments.exp_004_gomoku.final_integration.registry import Budget, DEMO_PRESETS, artifacts
from experiments.exp_004_gomoku.phase_5.curriculum import reconstruct
from experiments.exp_004_gomoku.phase_7d.validation import decide


@pytest.mark.parametrize("q", [-1,-.9,0,.3,1])
@pytest.mark.parametrize("ply", [0,100,224,225])
def test_probability_conservation(q,ply):
    r = estimate(q,ply)
    assert min(r)>=0 and sum(r)==pytest.approx(1)
    assert r.win-r.loss==pytest.approx(q)
    assert r.score==pytest.approx((1+q)/2)
    assert r.draw==pytest.approx(exp(-(225-ply)/25)*(1-abs(q)))
    assert r.black_view(-1)==(r.loss,r.draw,r.win)


@pytest.mark.parametrize("q", [None,float("nan"),float("inf"),-1.01,1.01])
def test_invalid_values_unavailable(q):
    assert estimate(q,8) is None
    assert estimate(q,8,exact=1)==(1,0,0)
    assert estimate(q,8,exact=0)==(0,1,0)
    assert estimate(q,8,exact=-1)==(0,0,1)


def test_labels_keep_units_and_share_configuration():
    assert FIXED_PRESETS["Standard"]==DEMO_PRESETS["Standard"]
    assert timed("Standard",DEMO_PRESETS["Standard"])=="Standard (3 s)"
    assert timed("Instant",None)=="Instant (No Search)"
    assert limits({"simulations":512,"nodes":128})=="512 simulations / 128 nodes"
    assert status("Playing",6.2,10.)=="Playing: 6.2 / 10.0 s"
    assert status("Continuous Analysis",24.6,None)=="Continuous Analysis: 24.6 s elapsed"


def uniform(requests):
    return [(np.ones(len(moves))/len(moves),0.) for _,moves in requests]


def test_stream_matches_unsampled_core_and_retains_one_tree():
    position = (112,113,127,128,111,81)
    state = reconstruct(position)
    options = dict(simulations=48,recorder=uniform)
    plain = decide(state,np.random.default_rng(19),"latest","cuda-graph","S3",**options)
    frames = []
    def receive(decision):
        frames.append(snapshot(state,position,1,1.,decision,False,"Independent Analysis",None))
    streamed = decide(state,np.random.default_rng(19),"latest","cuda-graph","S3",
                      stream=receive,stream_interval=0.,**options)
    assert streamed.action==plain.action
    for key in ("visits","q_values","probabilities","proof","simulations"):
        assert streamed.diagnostics.get(key)==plain.diagnostics.get(key)
    assert [f.simulations for f in frames]==list(range(1,49))
    for f in frames:
        assert all(dict(f.visits)[a]>0 for a,_ in f.q)
        assert sum(dict(f.visits).values())==f.simulations
    with pytest.raises(FrozenInstanceError):
        frames[0].elapsed=2.


def test_vcf_root_recommendation_preserves_certificate():
    moves = (108,0,109,14,110,224)
    state = reconstruct(moves)
    result = decide(state,np.random.default_rng(4),"latest","cuda-graph","S3",recorder=uniform)
    root = snapshot(state,moves,1,0.,result,True,"Independent Analysis",3.)
    assert root.proof_source=="vcf" and root.exact==1 and root.outcome()[0]==(1,0,0)
    assert root.recommended==(result.action,) and root.simulations==0


def test_live_and_playing_are_separate_and_stale_frames_rejected():
    game = Game()
    state = game.view().state
    live = game.analysis
    work = live.claim((),state,404)
    assert work is not LiveAnalysis().claim((),state,404)
    assert game.command("start",0,"1",settings=Settings("Human","Random"))
    assert game.command("move",1,"2",action=112)
    assert work.stop.is_set() and game.trajectory()==(112,)
    assert game.command("step",2,"3")
    job = game.claim()
    assert job.policy=="Random" and job.seed==404 and job.reuse=={"session":None}
    live.publish(work,status="Stale")
    assert live.status!="Stale"


def test_empty_black_s3_search_relays_black_telemetry():
    game = Game()
    live = game.analysis
    settings = Settings(POLICY,"Human",black_budget=Budget(seconds=3.))
    assert game.command("start",0,"start",settings=settings)
    assert not live.uses_playing_telemetry(game.playing_job())
    assert game.trajectory()==() and live.latest is None

    assert game.command("step",1,"step")
    job = game.claim()
    assert job.ply==0 and job.state.player==1 and live.uses_playing_telemetry(job)
    live.configure("fixed",1.,60.)
    assert not live.uses_playing_telemetry(job)
    live.configure("fixed",3.,60.)
    assert live.uses_playing_telemetry(job)
    assert live.claim((),job.state,job.seed,playing=True) is None

    decision = decide(job.state,np.random.default_rng(19),"latest","cuda-graph","S3",
                      simulations=16,recorder=uniform)
    root = snapshot(job.state,(),job.version,1.,decision,False,"Playing Engine Telemetry",3.)
    game.publish_playing(job,root)
    assert live.latest.player==1 and live.latest.recommended==(112,)

    assert game.command("reset",game.view().version,"reset")
    game.publish_playing(job,root)
    assert not live.uses_playing_telemetry(job)
    assert live.latest is None


def test_t31701_uses_its_own_telemetry_and_records_the_final_move():
    live = LiveAnalysis()
    assert not live.can_relay("t31701-s3",Budget(seconds=3.))
    assert live.can_relay("latest-s3",Budget(seconds=3.))
    live.configure("continuous",3.,60.,preference="playing")
    assert live.can_relay("t31701-s3",Budget(seconds=3.))
    assert not live.can_relay("t31701-pv",Budget(seconds=3.))
    live.configure("fixed",3.,60.)
    assert live.can_relay("t31701-s3",Budget(seconds=3.))
    assert not live.can_relay("t31701-s3",Budget(seconds=1.))

    position = (112,113)
    state = reconstruct(position)
    base = dict(candidates=(97,98,99,100),visits={97:10,98:10,99:10,100:10},simulations=40)
    streamed = snapshot(state,position,1,1.,Decision(97,base),False,"Playing Engine Telemetry",3.,strategy="t31701-s3")
    final = snapshot(state,position,1,3.,Decision(100,base),True,"Playing Engine Telemetry",3.,strategy="t31701-s3")
    assert 100 not in streamed.recommended
    assert final.chosen == final.recommended[0] == 100
    frame = asdict(final)
    assert frame["sha256"] == artifacts()["t31701"][1]
    validate_history(frame,state)
    with pytest.raises(ValueError,match="模型"):
        validate_history(frame | {"sha256":artifacts()["latest"][1]},state)
    with pytest.raises(ValueError,match="來源"):
        validate_history(frame | {"source":"Independent Analysis"},state)


def test_terminal_uses_game_rules_even_without_cuda():
    board = Board()
    prefix = (0,15,1,16,2,17,3,18,4)
    for action in prefix:
        board.make(action)
    live = LiveAnalysis()
    work = live.claim(prefix,board.snapshot(),202)
    live.run(work,"cpu",blocked=lambda:False,gpu_lock=None,prepare=lambda:None)
    assert live.latest.outcome()[0].black_view(work.state.player)==(1,0,0)


def test_auto_preview_waits_for_supported_result_and_then_expires():
    live = LiveAnalysis()
    board = Board().snapshot()
    assert live.defer_auto((),now=10.)
    work = live.claim((),board,19,preview=True)
    for count in (1,16):
        decision = decide(board,np.random.default_rng(19),"latest","cuda-graph","S3",
                          simulations=count,recorder=uniform)
        root = snapshot(board,(),work.id,.1,decision,False,"Independent Analysis",work.limit)
        live.publish(work,root)
        assert (root.supported_outcome()[0] is not None)==(count==16)
    assert live.defer_auto((),now=11.)
    assert live.defer_auto((),now=11.+AUTO_PREVIEW_SECONDS-.01)
    assert not live.defer_auto((),now=11.+AUTO_PREVIEW_SECONDS+.01)
    live.rewind(0)
    assert live.latest is None and live.defer_auto((),now=20.)
    assert not live.defer_auto((),now=23.)


def test_empty_board_single_candidate_does_not_invent_an_estimate():
    opening = Decision(112,dict(candidates=(112,),simulations=0,fallback=True))
    root = snapshot(Board().snapshot(),(),1,.1,opening,True,"Playing Engine Telemetry",.1)
    assert root.opening_only and root.recommended==(112,)
    assert root.exact is None and root.supported_outcome()==(None,None)


def test_continuous_analysis_reroots_and_isolates_s3_search():
    live = LiveAnalysis()
    empty = Board().snapshot()
    work = live.claim((),empty,42)
    session = live._search_session(work)
    options = dict(model="latest",backend="cuda-graph",variant="S3",
                   simulations=32,recorder=uniform,session=session,reuse_budget=32)
    first = decide(empty,np.random.default_rng(42),**options)
    child = session.root.children[0]
    assert first.action==112 and child.visits.sum()>0
    live.commit((),first.action)
    position = (first.action,)
    state = reconstruct(position)
    next_work = live.claim(position,state,42)
    assert live._search_session(next_work) is session
    assert session.root is child and session.state==state
    second = decide(state,np.random.default_rng(43),**options)
    d = second.diagnostics
    assert d["reuse_hit"] and d["inherited_visits"]>0 and d["inherited_fraction"]<=.2
    assert d["simulations"]==32 and sum(d["fresh_visits"].values())==32
    assert second.action in state.legal_actions()
    with pytest.raises(ValueError,match="model, backend or variant changed"):
        decide(state,np.random.default_rng(43),**(options | {"variant":"S2"}))
    live.rewind(0)
    assert live._search_session(live.claim((),empty,42)) is not session


def test_analysis_waits_for_play_priority_and_resumes_same_job(monkeypatch,tmp_path):
    live = LiveAnalysis()
    live.configure("fixed",.65,60.)
    state = reconstruct((112,113))
    work = live.claim((112,113),state,202)
    blocked, called = Event(), Event()
    blocked.set()
    class Inference:
        def raw(self,states):
            called.set()
            return np.zeros((1,225)),None
    monkeypatch.setattr(live_module,"unavailable",lambda *args:None)
    monkeypatch.setattr(live_module,"verified",lambda *args:None)
    monkeypatch.setattr(live_module,"inference",lambda *args:Inference())
    worker = Thread(target=live.run,args=(work,"cuda"),
                    kwargs=dict(blocked=blocked.is_set,gpu_lock=tmp_path/"neural.lock",prepare=lambda:None))
    worker.start()
    deadline = monotonic()+.5
    while live.status!="Paused for Playing Engine" and monotonic()<deadline:
        sleep(.01)
    assert live.status=="Paused for Playing Engine" and not called.is_set()
    blocked.clear()
    worker.join(2.)
    assert not worker.is_alive() and called.is_set()
    assert live.latest.job==work.id and live.latest.complete


def test_recorded_analysis_is_read_only_metadata_and_rejects_false_proof():
    import json
    from dataclasses import asdict

    moves = (108,0,109,14,110,224)
    state = reconstruct(moves)
    d = decide(state,np.random.default_rng(1),"latest","cuda-graph","S3",recorder=uniform)
    root = snapshot(state,moves,1,0.,d,True,"Independent Analysis",3.)
    data = dict(schema=1,size=15,seed=404,moves=[*moves,d.action],analysis=[dict(asdict(root),actual=d.action)])
    game = Game()
    record = json.loads(json.dumps(data))
    assert game.command("load",0,"load",action=record)
    record["analysis"][0]["exact"]=-1
    assert not game.command("load",game.view().version,"forged",action=record)
