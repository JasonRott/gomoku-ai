from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from threading import Event

import numpy as np
import pytest
from filelock import FileLock

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.core.policy import Decision
from experiments.exp_004_gomoku.demo.session import choose
from experiments.exp_004_gomoku.demo.web import artifacts
from experiments.exp_004_gomoku.demo.web import game as web_game
from experiments.exp_004_gomoku.demo.web.game import Game, Job, Settings, calculate
from experiments.exp_004_gomoku.phase_2.search import Config
from experiments.exp_004_gomoku.phase_6.policies import cached_model


def command(game, name, request_id=None, **kwargs):
    view = game.view()
    return game.command(name, view.version, request_id or f"{name}-{view.version}", **kwargs)


def test_human_match_confirms_rules_and_terminal_state():
    game = Game()
    assert command(game, "start", settings=Settings("Human", "Human"))
    board = Board()
    for action in (0, 15, 1, 16, 2, 17, 3, 18, 4):
        assert command(game, "move", action=action)
        board.make(action)
        assert game.view().state == board.snapshot()
    assert game.view().state.winner == 1
    assert not command(game, "move", action=19)
    assert game.claim() is None


def test_illegal_move_duplicate_and_concurrent_commands():
    game = Game()
    assert command(game, "start", settings=Settings("Human", "Human"))
    version = game.view().version
    with ThreadPoolExecutor(max_workers=2) as pool:
        requests = [pool.submit(game.command, "move", version, str(i), action=i) for i in (0, 1)]
        assert sum(future.result() for future in requests) == 1
    view = game.view()
    assert view.ply == 1
    assert not command(game, "move", action=view.last.action)
    assert not command(game, "move", action=225)
    assert not command(game, "move", action=True)
    assert command(game, "move", "same-request", action=2)
    assert not command(game, "move", "same-request", action=3)
    assert game.view().ply == 2


@pytest.mark.parametrize("command_name", ["pause", "reset", "disconnect"])
def test_in_flight_decision_cannot_commit_after_cancellation(command_name):
    game = Game()
    assert command(game, "start", settings=Settings("Random", "Tactical"))
    assert command(game, "auto")
    pending = game.claim()
    assert pending is not None and game.claim() is None
    if command_name == "disconnect":
        game.disconnect()
    else:
        assert command(game, command_name)
    assert pending.cancelled.is_set()
    assert not game.finish(pending, Decision(112))
    assert not game.view().auto and game.view().ply == 0
    if command_name == "reset":
        assert command(game, "start", settings=Settings("Tactical", "Human", 99))
    assert command(game, "step")
    current = game.claim()
    assert not game.finish(pending, Decision(112))
    assert game.finish(current, calculate(current))
    assert game.view().ply == 1


@pytest.mark.parametrize("decision,error", [(None, "模型無法載入"), (Decision(225), "")])
def test_invalid_or_failed_worker_releases_job_without_fallback(decision, error):
    game = Game()
    assert command(game, "start", settings=Settings("Random", "Tactical"))
    assert command(game, "auto")
    job = game.claim()
    assert not game.finish(job, decision, error)
    view = game.view()
    assert not view.auto and not view.working and view.notice and view.ply == 0


@pytest.mark.parametrize("black,white", [
    ("Random", "Tactical"), ("Human", "Enhanced DDQN"), ("Enhanced DDQN", "Human"),
])
def test_complete_match_matches_core(black, white):
    game, core = Game(), Board()
    assert command(game, "start", settings=Settings(black, white))
    assert command(game, "auto")
    while core.winner is None:
        policy = black if core.player == 1 else white
        if policy == "Human":
            action = core.legal_actions()[0]
            assert game.claim() is None
            assert command(game, "move", action=action)
        else:
            job = game.claim()
            assert job.state.perspective() == core.snapshot().perspective()
            actual = calculate(job)
            options = {"ddqn_path": artifacts.verified_weights(artifacts.ARTIFACT_ID), "device": "cpu"}
            expected = choose(core.snapshot(), "DDQN" if policy == "Enhanced DDQN" else policy, Config(),
                              404, len(core.history), **options)
            action = expected.action
            assert actual.action == expected.action
            if policy == "Enhanced DDQN":
                assert actual.diagnostics["q_values"] == expected.diagnostics["q_values"]
            assert game.finish(job, actual)
        core.make(action)
        assert game.view().state == core.snapshot()
    assert not game.view().auto and game.claim() is None


def test_cold_model_load_in_other_session_preserves_decisions():
    sessions = [Game(), Game(), Game()]
    for game in sessions[:2]:
        assert command(game, "start", settings=Settings("Random", "Enhanced DDQN"))
        assert command(game, "auto")
        first = game.claim()
        assert game.finish(first, calculate(first))
    warm = sessions[0].claim()
    expected = calculate(warm)
    cached_model.cache_clear()
    assert command(sessions[2], "start", settings=Settings("Enhanced DDQN", "Tactical", 17))
    assert command(sessions[2], "step")
    other = sessions[2].claim()
    assert sessions[2].finish(other, calculate(other))
    second = sessions[1].claim()
    for _ in range(4):
        sessions[1].view()
    actual = calculate(second)
    assert actual.action == expected.action
    assert actual.diagnostics["q_values"] == expected.diagnostics["q_values"]
    assert sessions[0].view().state == sessions[1].view().state
    assert sessions[2].view().state != sessions[0].view().state


def test_neural_slot_is_exclusive_and_released(monkeypatch, tmp_path):
    lock_path = tmp_path / "neural.lock"
    monkeypatch.setattr(web_game, "NEURAL_LOCK", lock_path)
    monkeypatch.setattr(web_game, "_prepare_torch", lambda: None)
    monkeypatch.setattr(web_game, "choose", lambda *args, **kwargs: Decision(112))
    job = Job(0, 0, Board().snapshot(), "Enhanced DDQN", 404, 0, Event())
    with FileLock(str(lock_path)):
        with pytest.raises(artifacts.ArtifactError, match="另一個本機 Portal"):
            calculate(job)
    assert calculate(job).action == 112


def test_artifact_missing_metadata_digest_and_id_are_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(artifacts, "ARTIFACT_DIR", tmp_path.resolve())
    with pytest.raises(artifacts.ArtifactError, match="未核准"):
        artifacts.verified_weights("arbitrary")
    with pytest.raises(artifacts.ArtifactError, match="找不到"):
        artifacts.verified_weights(artifacts.ARTIFACT_ID)
    weights = tmp_path / f"{artifacts.STEM}.model.pt"
    manifest = tmp_path / f"{artifacts.STEM}.json"
    weights.write_bytes(b"fixture")
    digest = sha256(b"fixture").hexdigest()
    monkeypatch.setattr(artifacts, "SHA256", digest)
    document = {
        "metadata": {
            "schema": 1, "rules": "freestyle-15-current-player-v1", "kind": "ddqn",
            "architecture": "local_v1", "training_mode": "enhanced",
            "config": {"width": 64, "blocks": 4, "global_context": True},
            "stats": {"transitions": artifacts.TRANSITIONS},
        },
        "sha256": {weights.name: digest},
    }
    manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(artifacts.ArtifactError, match="manifest"):
        artifacts.verified_weights(artifacts.ARTIFACT_ID)
    document["metadata"]["architecture"] = "global_context_v1"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    assert artifacts.verified_weights(artifacts.ARTIFACT_ID) == weights
    weights.write_bytes(b"changed contents")
    with pytest.raises(artifacts.ArtifactError, match="SHA-256"):
        artifacts.verified_weights(artifacts.ARTIFACT_ID)


@pytest.mark.skipif(os.environ.get("JASON_W2_TEST_CUDA") != "1", reason="CUDA requires an idle GPU")
def test_cuda_core_adapter_and_cpu_absolute_tolerance():
    import gomoku_ai.__main__
    import torch

    assert torch.cuda.is_available()
    for moves in ([112, 113, 97], [112, 113, 97, 127]):
        board = Board()
        for action in moves:
            board.make(action)
        job = Job(0, 0, board.snapshot(), "Enhanced DDQN", 404, len(moves), Event())
        cpu, gpu = calculate(job), calculate(job, "cuda")
        gpu_repeat = calculate(job, "cuda")
        options = {"ddqn_path": artifacts.verified_weights(artifacts.ARTIFACT_ID), "device": "cuda"}
        direct = choose(job.state, "DDQN", Config(), job.seed, job.ply, **options)
        assert cpu.action == gpu.action == gpu_repeat.action == direct.action
        assert gpu.diagnostics["q_values"] == gpu_repeat.diagnostics["q_values"] == direct.diagnostics["q_values"]
        difference = np.max(np.abs(np.array(list(cpu.diagnostics["q_values"].values()))
                                   - np.array(list(gpu.diagnostics["q_values"].values()))))
        print("ply", job.ply, "action", gpu.action, "max absolute Q difference", difference)
        assert difference < 1e-3


@pytest.mark.skipif(os.environ.get("JASON_W2_TEST_CUDA") != "1", reason="CUDA requires an idle GPU")
@pytest.mark.parametrize("policy", ["latest-s2", "latest-s3", "t31701-s2", "t31701-s3"])
def test_phase_7d_web_adapter_matches_frozen_core(policy):
    from experiments.exp_004_gomoku.final_integration.registry import Budget, STRATEGIES
    from experiments.exp_004_gomoku.phase_5.curriculum import reconstruct
    from experiments.exp_004_gomoku.phase_7d.validation import decide

    moves = (112, 113, 127, 128, 111, 81)
    state = reconstruct(moves)
    seed = 804240
    expected = STRATEGIES[policy]
    def core_rng():
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,len(moves),int(state.player==-1))))
    direct = decide(state,core_rng(),expected.artifact,expected.backend,expected.method,simulations=32,detailed=True)
    first = calculate(Job(0,0,state,policy,seed,len(moves),Event(),Budget(simulations=32),moves=moves), "cuda")
    separate = calculate(Job(1,1,state,policy,seed,len(moves),Event(),Budget(simulations=32),moves=moves), "cuda")
    assert first.action == direct.action == separate.action
    for key in ("candidates","visits","probabilities","q_values","simulations"):
        assert first.diagnostics[key] == direct.diagnostics[key] == separate.diagnostics[key]
    assert first.diagnostics["native_prior"] == separate.diagnostics["native_prior"]
    assert first.diagnostics["strategy"]["backend"] == "cuda-graph"
    assert state == reconstruct(moves)
