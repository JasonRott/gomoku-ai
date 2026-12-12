"""Run in the isolated PyTorch test process."""
import numpy as np
import torch

from ...phase_4.candidates import radius_2
from ...phase_4c.filtering import FORCED_LOSS, MUST_BLOCK, WIN_NOW, winning_actions
from ..batched import BatchInference, drive, puct_requests
from ..curriculum import Opening, reconstruct
from ..formal_cases import fixed_cases
from ..profiling import initialize
from ..selfplay import run_round
from .experiment import guidance
from .targets import augment_sample, masked_policy_mean, policy_terms, training_sample


def uniform(requests):
    return [(np.ones(len(actions))/len(actions), .23) for _, actions in requests]


def test_direct_moves_policy_mask_and_exact_value():
    seen = set()
    for moves in fixed_cases().values():
        state = reconstruct(moves)
        own, threats = winning_actions(state)
        if not own and not threats:
            continue
        d = drive(puct_requests(state, np.random.default_rng(8), enhanced=True, beta=.5,
                                noise=True, temperature=True), lambda _: (_ for _ in ()).throw(AssertionError()))
        sample = training_sample(state, d.diagnostics, -state.player)
        assert d.diagnostics["simulations"] == 0 and not d.diagnostics["fallback"] and not d.diagnostics["visits"]
        policy = np.frombuffer(sample.policy, np.float32)
        reason = WIN_NOW if own else MUST_BLOCK if len(threats) == 1 else FORCED_LOSS
        seen.add(reason)
        assert d.action in (own or threats) and sample.source == reason
        assert sample.terminal_outcome == -1
        if reason == WIN_NOW:
            np.testing.assert_allclose(policy[list(own)], 1/len(own))
            assert sample.outcome == 1 and sample.exact
        elif reason == MUST_BLOCK:
            assert policy[threats[0]] == 1 and sample.outcome == -1 and not sample.exact
        else:
            assert not sample.policy_valid and not policy.any() and sample.outcome == -1 and sample.exact
        changed = augment_sample(sample, 5)
        assert changed.policy_valid == sample.policy_valid and changed.terminal_outcome == -1
    assert seen == {WIN_NOW, MUST_BLOCK, FORCED_LOSS}


def test_root_candidates_prior_scope_and_masked_gradient(monkeypatch):
    empty = reconstruct(())
    count = []

    def pattern(board, legal, check):
        count.append(legal)
        return np.ones(len(legal))/len(legal)

    from .. import batched
    monkeypatch.setattr(batched, "pattern_distribution", pattern)
    d = drive(puct_requests(empty, np.random.default_rng(4), simulations=6, enhanced=True, beta=.5,
                            noise=True), uniform)
    assert count == [(112,)] and d.action == 112
    assert d.diagnostics["noise_tv"] == 0 and d.diagnostics["simulations"] == 6
    d = drive(puct_requests(empty, np.random.default_rng(4), simulations=6, enhanced=True, beta=0.), uniform)
    assert count == [(112,)] and d.diagnostics["visits"] == {112: 6}
    assert [guidance(g) for g in (0,1200,2400,4000)] == [.5,.25,0.,0.]
    logits = torch.zeros((2,3), requires_grad=True)
    terms = policy_terms(logits, torch.ones_like(logits,dtype=torch.bool), torch.tensor([[1.,0,0],[0,0,0]]))
    policy = masked_policy_mean(terms, torch.tensor([False,False]))
    policy.backward()
    assert policy.item() == 0. and logits.grad.count_nonzero().item() == 0
    assert torch.isclose(masked_policy_mean(terms, torch.tensor([True,False])), torch.tensor(np.log(3.),dtype=torch.float32))


def test_internal_singleton_exact_and_batched_legal_candidates():
    # Three black stones and a blocked endpoint. Adding at 110 gives White a unique defense at 114.
    one = reconstruct([111, 109, 112, 1, 113, 3])
    # Three black stones with open endpoints. Extending creates a White forced loss.
    two = reconstruct([111, 0, 112, 2, 113, 4])
    for state, expected in ((one, "internal_singletons"), (two, "internal_exact")):
        def prioritize(req):
            result = []
            for s, legal in req:
                assert tuple(legal) == radius_2(s)
                p = np.ones(len(legal))/len(legal)
                if s == state:
                    p[:] = 0.
                    p[list(legal).index(110)] = 1.
                result.append((p, .23))
            return result
        d = drive(puct_requests(state, np.random.default_rng(8), simulations=8, enhanced=True), prioritize)
        assert d.diagnostics[expected] > 0
        if expected == "internal_exact":
            assert d.diagnostics["q_values"][110] == 1
    model = initialize(torch.device("cpu"), 4, 1)
    batch = BatchInference(model)
    priors = batch([(one, radius_2(one)), (two, radius_2(two))])
    assert all(np.isclose(p.sum(), 1.) for p, _ in priors)
    starts = [Opening("Empty", "", 0, ()), Opening("General", "", 1, (112,))]
    a, _, _ = run_round(model, starts, [1, 2], 4, 2, max_plies=2, betas=[.5,0.])
    b, _, _ = run_round(model, starts, [1, 2], 4, 2, max_plies=2, betas=[.5,0.])
    assert [g["moves"] for g in a] == [g["moves"] for g in b]
