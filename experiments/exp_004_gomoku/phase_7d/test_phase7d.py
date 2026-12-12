import json

import numpy as np
import pytest
import torch

from .backend import BatchOne
from .incremental import IncrementalPatterns
from .opening_audit import d4, indexed_history, transform
from .proofs import Proof, Solved, vcf, verify
from .rapfi_audit import ContinuousRapfi, entries
from .reporting import final_selection
from ..core.board import Board
from ..core.policy import Decision
from ..phase_2.search import Config, alpha_beta, profiles
from ..phase_5.batched import drive, puct_requests
from ..phase_5.curriculum import reconstruct
from ..phase_7a.evaluator import DDQNInference


def test_final_selection_serializes_bootstrap_result():
    config = dict(checkpoint="latest", variant="S2", backend="cuda-graph",
                  weights={"latest": {"sha256": "test"}})
    scores = [dict(cohort="Stochastic", left="latest-pv", right="new-latest",
                   paired_score=np.float64(.1), score_lo=np.float64(.025),
                   score_hi=np.float64(.2))]
    result = json.loads(json.dumps(final_selection(config, scores)))
    assert result["evidence_of_gain"] is True
    assert result["work_strategy"] == "new-latest"
    assert result["conditional_95"] == pytest.approx([.8,.975])


def test_incremental_restores_profiles_through_make_unmake():
    board = Board()
    incremental = IncrementalPatterns(board)
    moves = [112,113,127,97,128,129,145,96,81,110,95,68,82,83,111,143,79,63]
    for action in moves:
        incremental.make(action,board.player)
        board.make(action)
        assert incremental.profiles(board.player)==profiles(board)
    for _ in moves:
        board.unmake()
        incremental.unmake()
        assert incremental.profiles(board.player)==profiles(board)


def test_incremental_alpha_beta_fixed_budget():
    state = reconstruct([112,113,127,97,128,129,145,96,81,110])
    cfg = Config(depth=225,nodes=512,seconds=None)
    a = alpha_beta(state,state.legal_actions(),cfg,np.random.default_rng(2))
    b = alpha_beta(state,state.legal_actions(),cfg,np.random.default_rng(2),pattern_factory=IncrementalPatterns)
    assert a.action==b.action
    assert {k:v for k,v in a.diagnostics.items() if k!="seconds"}=={
           k:v for k,v in b.diagnostics.items() if k!="seconds"}


def test_batch_one_cpu_planes_and_outputs():
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Flatten(),torch.nn.Linear(450,225)).eval()
    fast = BatchOne(model,"DDQN-PV","cpu-buffer")
    ref = DDQNInference(model,"DDQN-PV")
    for moves in ([112],[112,113,127]):
        state = reconstruct(moves)
        assert np.array_equal(ref.raw([state])[0],fast.raw([state])[0])
        (p,v), = fast([(state,state.legal_actions())])
        assert np.isclose(p.sum(),1) and -1<=v<=1


def test_root_vcf_and_independent_full_board_verifier():
    state = reconstruct([108,0,109,14,110,224])
    certificate, stats = vcf(state,seconds=1.)
    assert certificate is not None and verify(state,certificate)
    assert stats["nodes"]>0
    assert not verify(state,Proof(-1,"complete",certificate.children))
    counterwin = reconstruct([108,135,109,136,110,137,35,138])
    fake = Proof(1,"choice",((107,Proof(-1,"exact")),))
    assert not verify(counterwin,fake)
    assert vcf(counterwin)[0] is None
    forced_loss = reconstruct([108,130,109,131,110,132,35,133])
    assert vcf(forced_loss)[0] is None
    assert verify(forced_loss,Proof(-1,"exact"))
    assert not verify(forced_loss,Proof(1,"exact"))


def test_solved_propagation_returns_certified_move():
    state = reconstruct([108,0,109,14,110,224])

    def uniform(requests):
        return [(np.ones(len(a))/len(a),0.) for _,a in requests]

    solved = Solved(state)
    d = drive(puct_requests(state,np.random.default_rng(3),simulations=512,enhanced=True,solved=solved),uniform)
    proof = d.diagnostics["proof"]
    assert proof.value==1 and proof.move==d.action and verify(state,proof)
    assert d.diagnostics["simulations"]<512
    assert sum(d.diagnostics["visits"].values())==d.diagnostics["simulations"]


def test_protocol_chronology_and_d4_trajectory():
    moves = [112,126,97,127,128,110]
    assert entries(moves,ordered=True)[0]=="7,7,1"
    assert entries(moves[:-1],ordered=True)[0]=="7,7,2"
    old = indexed_history(moves)
    assert old["passes"]==1 and old["wrong_to_move"]
    assert d4(moves)==d4([transform(a,5) for a in moves])
    assert d4(moves)!=d4(list(reversed(moves)))


def test_continuous_engine_feeds_only_new_opponent_move():
    class Engine(ContinuousRapfi):
        def __init__(self):
            self.history = []
            self.commands = []

        def request(self,state,seconds,commands):
            self.commands.extend(commands)
            return Decision(min(state.legal_actions()))

    black = Engine()
    a = black.choose(reconstruct([]),3.,[]).action
    black.choose(reconstruct([a,112]),3.,[a,112])
    assert black.commands==["BEGIN","TURN 7,7"]
    white = Engine()
    white.choose(reconstruct([112]),3.,[112])
    assert white.commands==["TURN 7,7"]
    with pytest.raises(ValueError,match="not synchronized"):
        white.choose(reconstruct([113,0,112]),3.,[113,0,112])
