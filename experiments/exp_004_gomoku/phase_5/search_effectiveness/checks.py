"""Checks isolated in the PyTorch regression subprocess."""
import numpy as np

from ...core.policy import Decision
from ..batched import drive, puct_requests
from ..curriculum import reconstruct
from ..formal_audit import Trace
from .solver import FULL, Solver, actions, bits, from_moves, win_points
from .fixed import details


def fake(requests):
    output=[]
    for s,legal in requests:
        p=np.array([1+a%11 for a in legal],dtype=float)
        output.append((p/p.sum(),.27 if s.player==1 else -.17))
    return output


def test_search_checkpoint_prefix_and_untouched_rng():
    state=reconstruct([112,113,127,128,80,81,95])
    sizes=(64,128,256)
    for options in ({},dict(enhanced=True),dict(enhanced=True,uniform_prior=True,zero_value=True)):
        snapshots={}
        rng=np.random.default_rng(81)
        actual=drive(puct_requests(state,rng,simulations=256,collect_metrics=True,detailed=True,
                                    checkpoints=sizes[:-1],observe=snapshots.__setitem__,**options),fake)
        snapshots[256]=actual
        for size in sizes:
            clone=np.random.default_rng(81)
            expected=drive(puct_requests(state,clone,simulations=size,collect_metrics=True,detailed=True,**options),fake)
            assert snapshots[size].action==expected.action
            for key in ("visits","q_values","probabilities","tree_depth_distribution","pv","first_visits","root_value"):
                assert snapshots[size].diagnostics[key]==expected.diagnostics[key]
        assert rng.bit_generator.state==clone.bit_generator.state
        if options.get("zero_value"):
            assert actual.diagnostics["inference_calls"]==0


def test_bounded_proof_matches_unpruned_full_game():
    # Draw fixture with no five. The last 7 moves leave enough full-legal branches to enumerate to ply five.
    # It is constructed by alternating the two colors in the known two-by-two draw tiling.
    cells={s:[a for a in range(225) if (1 if (a//15+2*(a%15))%4<2 else -1)==s] for s in (1,-1)}
    moves=[cells[1 if i%2==0 else -1][i//2] for i in range(218)]

    def full(own, other, plies, attack):
        if not plies:
            return False
        empty=FULL^(own|other)
        if not empty:
            return False
        if attack:
            win=win_points(own,other)
            return any(bool(bit&win) or full(own|bit,other,plies-1,False) for bit in bits(empty))
        win=win_points(other,own)
        return all(not bit&win and full(own,other|bit,plies-1,True) for bit in bits(empty))

    for seed in range(12):
        rng=np.random.default_rng(seed)
        sequence=moves.copy()
        for offset in (0,1):
            subset=sequence[offset::2]
            rng.shuffle(subset)
            sequence[offset::2]=subset
        sequence=sequence[:212+2*(seed%4)]
        trace=Trace()
        for move in sequence:
            trace.place(move)
        own,other=from_moves(sequence)
        assert set(actions(win_points(own,other)))==set(trace.targets[1])
        assert set(actions(win_points(other,own)))==set(trace.targets[-1])
        for horizon in (3,5):
            actual=set(Solver().root_actions(own,other,horizon))
            known=win_points(own,other)
            expected={bit for bit in bits(FULL^(own|other))
                      if bit&known or full(own|bit,other,horizon-1,False)}
            assert actual==expected


def test_zero_unknown_keeps_exact_values():
    state=reconstruct([111,0,112,2,113,4])
    def biased(requests):
        return [(np.array([1. if a==110 else 0. for a in legal]) if s==state else np.ones(len(legal))/len(legal),-.9)
                for s,legal in requests]
    result=drive(puct_requests(state,np.random.default_rng(5),simulations=32,enhanced=True,zero_value=True),biased)
    assert result.diagnostics["internal_exact"]>0 and result.diagnostics["q_values"][110]==1.
    result=drive(puct_requests(reconstruct(()),np.random.default_rng(5),simulations=8,enhanced=True,zero_value=True),fake)
    assert result.diagnostics["q_values"]=={112:0.}


def test_classical_diagnostics_keep_missing_q():
    state=reconstruct([112])
    case=dict(suite="new",family="example",goal="unknown",horizon=5,color=-1,correct=[])
    raw={a:1/224 for a in state.legal_actions()}
    d=Decision(113,dict(visits={113:1,114:0},q_values={113:.5,114:None},simulations=1,seconds=.01,
                        exact_leaf_returns={"win":1,"loss":0}))
    row=details("case",case,state,"C2",1,d,raw,113,0.,.01,"4000")
    assert [a["q"] for a in row["top3"]]==[.5,None]
    assert row["exact_leaves"]==1


def test_time_limit_fallback_does_not_claim_a_simulation(monkeypatch):
    from .. import batched
    stamps=iter((0.,.01,.11,.12))
    monkeypatch.setattr(batched,"perf_counter",lambda: next(stamps))
    state=reconstruct(())
    d=drive(puct_requests(state,np.random.default_rng(2),seconds=.1,enhanced=True,collect_metrics=True),fake)
    assert d.action==112
    assert d.diagnostics["fallback"] and not d.diagnostics["simulations"]
    assert d.diagnostics["inference_calls"]==1
    assert not d.diagnostics["exact_tactical_decision"]
