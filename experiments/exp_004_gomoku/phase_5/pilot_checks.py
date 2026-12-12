from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.learning.checkpoints import RULES, load_model
from experiments.exp_004_gomoku.learning.neural import AZ_CONTEXT, Network
from experiments.exp_004_gomoku.learning.storage import Replay, augment, permutation
from experiments.exp_004_gomoku.phase_4.mcts import search
from experiments.exp_004_gomoku.phase_4c.cases import positions
from experiments.exp_004_gomoku.phase_5 import training
from experiments.exp_004_gomoku.phase_5.batched import BatchInference, drive, puct_requests
from experiments.exp_004_gomoku.phase_5.curriculum import Opening, SCHEDULE, canonical, held_out_keys, reconstruct, select, stage
from experiments.exp_004_gomoku.phase_5.selfplay import make_position, run_round, temperature_for_ply


@pytest.fixture(scope="module", autouse=True)
def torch_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_architecture_and_old_weights_only_formats(tmp_path):
    model = Network("az", architecture=AZ_CONTEXT)
    out, value = model(torch.zeros(2, 2, 15, 15))
    assert out.shape == (2, 225) and value.shape == (2,)
    assert sum(p.numel() for p in model.parameters()) == 317378
    assert (value.abs() <= 1).all()
    for kind, architecture in (("az", None), ("ddqn", None), ("ddqn", "global_context_v1"), ("az", AZ_CONTEXT)):
        original = Network(kind, 4, 0, architecture=architecture)
        meta = dict(schema=1, rules=RULES, kind=kind, config=dict(width=4, blocks=0))
        if architecture is not None:
            meta["architecture"] = architecture
        path = tmp_path / "test.model.pt"
        torch.save(dict(metadata=meta, model=original.state_dict()), path)
        loaded, _ = load_model(path, kind, torch.device("cpu"))
        for name, tensor in loaded.state_dict().items():
            torch.testing.assert_close(tensor, original.state_dict()[name])


def fake_evaluator(state, legal):
    priors = np.arange(1, len(legal)+1, dtype=np.float64)
    return priors / priors.sum(), sum(state.perspective()[::2]) / state.size**2


def test_sequential_puct_matches_original_including_rng_and_negamax():
    for name in ("quiet", "direct_win", "late"):
        state = reconstruct(positions()[name])
        for extra in ({}, dict(noise=True, temperature=True)):
            r1, r2 = np.random.default_rng(911), np.random.default_rng(911)
            original = search(state, r1, simulations=32, evaluator=fake_evaluator, **extra)
            worker = puct_requests(state, r2, simulations=32, **extra)
            request = next(worker)
            while True:
                try:
                    request = worker.send(fake_evaluator(*request))
                except StopIteration as done:
                    current = done.value
                    break
            assert original.action == current.action
            assert r1.bit_generator.state == r2.bit_generator.state
            for key in ("simulations", "visits", "q_values", "probabilities", "inference_calls"):
                assert original.diagnostics[key] == current.diagnostics[key]


def test_neural_batch_correctness_and_full_policy():
    torch.manual_seed(700)
    model = Network("az", 4, 1, architecture=AZ_CONTEXT).eval()
    names = ("quiet", "white_diagonal_gap_win", "late", "middle")
    states = [reconstruct(positions()[name]) for name in names]
    requests = [(state, state.legal_actions()) for state in states]
    infer = BatchInference(model)
    batched = infer(requests)
    for req, (priors, value) in zip(requests, batched, strict=True):
        (p0, v0), = infer([req])
        np.testing.assert_allclose(priors, p0, rtol=1e-5, atol=1e-7)
        assert np.isclose(value, v0, atol=1e-6) and np.isclose(priors.sum(), 1)
        d = drive(puct_requests(req[0], np.random.default_rng(411), simulations=7), BatchInference(model))
        _, target, side = make_position(req[0], d.diagnostics["visits"])
        target = np.frombuffer(target, np.float32)
        assert np.isclose(target.sum(), 1) and side == req[0].player
        assert tuple(d.diagnostics["visits"]) == req[1]
        assert set(np.flatnonzero(target)).issubset(req[1])


def test_batch_tail_reproducible_real_terminal_labels():
    colors = [[], []]
    for a in range(225):
        r, c = divmod(a, 15)
        colors[(r+2*c)%4 >= 2].append(a)
    moves = tuple(a for pair in zip(colors[0][:111], colors[1][:111]) for a in pair)
    openings = [Opening("General", "fixture", i, moves[:-i] if i else moves) for i in range(3)]
    model = Network("az", 4, 0, architecture=AZ_CONTEXT).eval()
    first, counts, _ = run_round(model, openings, (31,32,33), 4, 2)
    second, _, _ = run_round(model, openings, (31,32,33), 4, 2)
    assert first == second and counts.histogram.get(1) and counts.histogram.get(2)
    for game in first:
        length = len(game["opening"].moves)
        assert len(game["samples"]) == len(game["moves"]) - length
        for i, sample in enumerate(game["samples"]):
            assert sample.outcome == game["winner"] * (1 if (length+i)%2 == 0 else -1)


def test_curriculum_timing_d4_and_warmup():
    assert [stage(n, 1000) for n in (0,299,300,599,600,999)] == list("AABBCC")
    assert SCHEDULE[stage(300, 1000)] == (.60, .30, .10)
    assert SCHEDULE[stage(600, 1000)] == (1., 0., 0.)
    assert temperature_for_ply(19) and not temperature_for_ply(20)
    left, right = np.random.default_rng(333), np.random.default_rng(333)
    opens = [select(left, "A") for _ in range(20)]
    assert opens == [select(right, "A") for _ in opens]
    assert {item.family for item in opens} == {"General", "Empty", "Tactical"}
    assert all(canonical(reconstruct(item.moves)) not in held_out_keys() for item in opens)
    assert all(not select(left, "C").moves for _ in range(4))
    assert training.credit(0, 1500, 2048, 8, 256, 0) == (0,0,0)
    assert training.credit(2000, 90, 2048, 8, 256, 0) == (1,80,42)
    assert training.credit(2090, 22, 2048, 8, 256, 80) == (1,0,22)
    replay = Replay(4)
    for i in range(7):
        replay.add(i)
    assert sorted(replay.items) == [3,4,5,6]
    state = reconstruct(positions()["quiet"])
    action = state.legal_actions()[0]
    packed, policy, _ = make_position(state, {action: 1})
    from experiments.exp_004_gomoku.learning.storage import Position
    item = Position(packed, policy, -1)
    for sym in range(8):
        transformed = augment(item, sym)
        mapped = permutation(state.size, sym)[0][action]
        assert np.frombuffer(transformed.policy, np.float32)[mapped] == 1
        assert np.frombuffer(transformed.board, np.int8)[mapped] == 0 and transformed.outcome == -1


def test_round_resume_restores_optimizer_replay_rng_credit(tmp_path, monkeypatch):
    fixed = Opening("General", "recovery_fixture", 12, tuple(positions()["late"]))
    monkeypatch.setattr(training, "select", lambda *_: fixed)
    config = SimpleNamespace(**(training.DEFAULTS | dict(width=4, blocks=0, capacity=64, warmup=8,
                                                        batch=4, round_games=2, simulations=2, inference_batch=2)))
    device = torch.device("cpu")
    genuine = training.run_round
    calls = 0

    def interrupt_second(*args, **options):
        nonlocal calls
        calls += 1
        if calls == 2:
            checks = iter((False, False, True))
            options["stop"] = lambda: next(checks, True)
        return genuine(*args, **options)

    monkeypatch.setattr(training, "run_round", interrupt_second)
    first = training.train(tmp_path/"split", config, device, 4)
    assert first["games"] == 2
    monkeypatch.setattr(training, "run_round", genuine)
    final = training.train(tmp_path/"split", config, device, 4, resume=True)
    complete = training.train(tmp_path/"whole", config, device, 4)
    for key in ("games", "transitions", "updates", "evictions", "version", "update_credit", "eligible"):
        assert final[key] == complete[key]
    a, b = [torch.load(Path(tmp_path, path, "latest.resume.pt"), weights_only=False) for path in ("split", "whole")]
    assert a["extension"]["streams"] == b["extension"]["streams"]
    assert a["replay"].items == b["replay"].items
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    for key, state in a["optimizer"]["state"].items():
        for field, tensor in state.items():
            torch.testing.assert_close(tensor, b["optimizer"]["state"][key][field], atol=0, rtol=0)
    for name, value in a["model"].items():
        torch.testing.assert_close(value, b["model"][name], atol=0, rtol=0)
