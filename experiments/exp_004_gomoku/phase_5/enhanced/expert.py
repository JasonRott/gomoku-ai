"""Balanced expert policy targets and a policy-only warm start."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ...core.board import Board
from ...learning.checkpoints import load_model, save
from ...learning.neural import AZ_CONTEXT, Network, device_for, planes
from ...learning.storage import Replay, encode, permutation
from ...phase_3.enhanced.behavior import softmax
from ...phase_3.enhanced.runtime import emit, lock, verify
from ...phase_4.candidates import radius_2
from ...phase_4c.filtering import FORCED_LOSS, MUST_BLOCK, WIN_NOW, tactical_filter
from ..batched import pattern_distribution
from ..curriculum import canonical, reconstruct, tactical
from ..formal_audit import Trace
from .experiment import EXPERT_SEED, INIT, MODE, TEACHER, TEACHER_SHA, excluded_states
from .targets import policy_terms

DDQN_TEMP = .20


def varied_prefix(rng, i):
    if i % 8 == 0:
        seed = int(rng.integers(2**63))
        return tactical(seed, np.random.default_rng(seed)).moves, "motif"
    limits = ((2, 20), (20, 50), (50, 96))
    lo, hi = limits[i % 3]
    count = int(rng.integers(lo, hi))
    board, moves = Board(), []
    mode = ("full", "local", "mixed")[(i//3) % 3]
    for j in range(count):
        local = mode == "local" or (mode == "mixed" and j % 3 != 0)
        action = int(rng.choice(radius_2(board) if local else board.legal_actions()))
        board.make(action)
        if board.winner is not None:
            break
        moves.append(action)
    return tuple(moves), mode


def expert_states(train=10000, valid=600):
    rng = np.random.default_rng(EXPERT_SEED)
    seen = set(excluded_states())
    items = []
    for split, size in (("train", train), ("validation", valid)):
        for teacher in ("ddqn", "pattern"):
            side_size = size//2
            tactical_count = side_size//10
            for label, quota in ((WIN_NOW, tactical_count), (MUST_BLOCK, tactical_count),
                                 ("general", side_size-2*tactical_count)):
                accepted = attempts = 0
                while accepted < quota:
                    attempts += 1
                    if label == "general":
                        moves, origin = varied_prefix(rng, attempts)
                    else:
                        seed = int(rng.integers(2**63))
                        opening = tactical(seed, np.random.default_rng(seed))
                        moves, origin = opening.moves, opening.source
                    state = reconstruct(moves)
                    choice = tactical_filter(state, ())
                    if choice.reason == FORCED_LOSS or (choice.reason or "general") != label:
                        continue
                    key = canonical(state)
                    if key in seen:
                        continue
                    seen.add(key)
                    actions = choice.actions or radius_2(state)
                    items.append((state, actions, dict(split=split, teacher=teacher, source=label, origin=origin,
                                                        side=state.player, plies=len(moves), moves=list(moves))))
                    accepted += 1
                    if len(items) % 1000 == 0:
                        emit(f"Generated {len(items)}/{train+valid} unique expert positions")
    return items


def expert_dataset(items, teacher, device):
    x = np.asarray([np.frombuffer(encode(state), np.int8).reshape(15, 15) for state, _, _ in items])
    targets = np.zeros((len(x), 225), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(x), 64):
            chunk = items[start:start+64]
            ddqn = [j for j, (_, _, meta) in enumerate(chunk) if meta["teacher"] == "ddqn" and meta["source"] == "general"]
            scores = teacher(planes(x[start+np.asarray(ddqn, dtype=int)], device)).cpu().numpy() if ddqn else ()
            predictions = dict(zip(ddqn, scores, strict=True))
            for j, (state, actions, meta) in enumerate(chunk):
                if meta["source"] != "general":
                    probabilities = np.full(len(actions), 1/len(actions))
                elif meta["teacher"] == "ddqn":
                    probabilities = softmax(predictions[j][list(actions)], DDQN_TEMP)
                else:
                    probabilities = pattern_distribution(state, actions, lambda: None)
                targets[start+j, list(actions)] = probabilities
                positive = probabilities[probabilities > 0]
                meta["entropy"] = float(-(positive*np.log(positive)).sum())
                meta["top_mass"] = float(probabilities.max())
    return x, targets


def validate_dataset(items, targets):
    seen = set(excluded_states())
    for (state, actions, meta), pi in zip(items, targets, strict=True):
        trace = Trace()
        for move in meta["moves"]:
            trace.place(move)
        assert trace.winner is None and tuple(trace.cells) == state.cells and trace.side == state.player
        wins, attacks = trace.targets[trace.side], trace.targets[-trace.side]
        expected = WIN_NOW if wins else MUST_BLOCK if len(attacks) == 1 else FORCED_LOSS if attacks else "general"
        assert expected == meta["source"] and expected != FORCED_LOSS
        key = canonical(state)
        covered = set(np.flatnonzero(pi))
        assert key not in seen and covered <= set(actions) <= set(state.legal_actions())
        assert np.isfinite(pi).all() and (pi >= 0).all() and np.isclose(pi.sum(), 1.)
        if expected != "general":
            correct = set(wins or attacks)
            assert covered == correct and np.allclose(pi[list(correct)], 1/len(correct))
        seen.add(key)


def save_stage(output, name, learner, rng, updates):
    cfg = SimpleNamespace(width=64, blocks=4, lr=1e-4, init_seed=INIT, teacher_sha=TEACHER_SHA)
    save(output, name, "az", cfg, learner, Replay(10000), rng, dict(games=0, transitions=0, updates=updates),
         extension=dict(mode=MODE, stage=name))
    verify(output/f"{name}.json")


def fit(output, device, teacher_path, train, valid, updates):
    if train % 20 or valid % 20 or min(train, valid, updates) < 1:
        raise ValueError("Use positive expert split sizes divisible by 20")
    with teacher_path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != TEACHER_SHA:
            raise ValueError("Expert teacher must be the verified Enhanced DDQN 1M checkpoint")
    started = perf_counter()
    teacher, _ = load_model(teacher_path, "ddqn", device)
    items = expert_states(train, valid)
    x, targets = expert_dataset(items, teacher, device)
    validate_dataset(items, targets)
    data_seconds = perf_counter()-started
    metadata = [meta for _, _, meta in items]
    np.savez_compressed(output/"dataset.npz", boards=x, policy=targets)
    with (output/"expert_positions.jsonl").open("w", encoding="utf-8") as stream:
        for row in metadata:
            stream.write(json.dumps(row, separators=(",", ":"))+"\n")
    del teacher
    torch.manual_seed(INIT)
    model = Network("az", 64, 4, architecture=AZ_CONTEXT).to(device)
    value_init = {name: tensor.detach().clone() for name, tensor in model.value.state_dict().items()}
    optimizer = torch.optim.Adam([*model.backbone.parameters(), *model.actions.parameters()], lr=1e-4)
    learner = SimpleNamespace(model=model, optimizer=optimizer, device=device)
    rng = np.random.default_rng(np.random.SeedSequence(EXPERT_SEED, spawn_key=(1,)))
    save_stage(output, "random_init", learner, rng, 0)

    def loss_for(indices, symbols=None):
        boards, target = x[indices], targets[indices]
        if symbols is not None:
            rev = np.stack([permutation(15, int(s))[1] for s in symbols])
            boards = np.take_along_axis(boards.reshape(-1, 225), rev, axis=1).reshape(-1, 15, 15)
            target = np.take_along_axis(target, rev, axis=1)
        logits, _ = model(planes(boards, device))
        legal = torch.as_tensor(boards.reshape(-1, 225) == 0, device=device)
        y = torch.as_tensor(target, device=device)
        terms = policy_terms(logits, legal, y)
        action = logits.masked_fill(~legal, -torch.inf).argmax(1)
        top = y.gather(1, action[:, None]).squeeze(1) == y.amax(1)
        return terms, top

    @torch.inference_mode()
    def validation():
        summaries = {}
        for key in ("all", "general", WIN_NOW, MUST_BLOCK):
            ix = [i for i in range(train, len(items)) if key == "all" or metadata[i]["source"] == key]
            if ix:
                batches = [loss_for(ix[j:j+64]) for j in range(0, len(ix), 64)]
                summaries[key] = dict(n=len(ix), policy_ce=float(torch.cat([a for a, _ in batches]).mean()),
                                      accuracy=float(torch.cat([b for _, b in batches]).float().mean()))
        return summaries

    start = validation()
    fit_started = perf_counter()
    for i in range(updates):
        ix = rng.choice(train, min(train, 256), replace=False)
        terms, _ = loss_for(ix, rng.integers(8, size=len(ix)))
        optimizer.zero_grad(set_to_none=True)
        loss = terms.mean()
        loss.backward()
        optimizer.step()
        if (i+1) % 25 == 0 or i+1 == updates:
            emit(f"Expert policy update {i+1}/{updates}, CE {loss.item():.4f}")
    fit_seconds = perf_counter()-fit_started
    assert all(torch.equal(value_init[key], value) for key, value in model.value.state_dict().items())
    assert all(p.grad is None for p in model.value.parameters())
    save_stage(output, "pretrained", learner, rng, updates)
    counts = Counter("/".join((r["split"], r["teacher"], r["source"])) for r in metadata)
    distribution = {key: dict(n=count, entropy=float(np.mean([r["entropy"] for r in metadata if
                    "/".join((r["split"],r["teacher"],r["source"])) == key]))) for key, count in counts.items()}
    config = dict(training_positions=train, validation_positions=valid, unique_positions=len(items), updates=updates,
                  init_seed=INIT, dataset_seed=EXPERT_SEED, ddqn_temperature=DDQN_TEMP, pattern_temperature=50.,
                  teacher_sha256=TEACHER_SHA, validation_before=start, validation_after=validation(),
                  distribution=distribution, data_seconds=data_seconds, fit_seconds=fit_seconds,
                  total_seconds=perf_counter()-started, value_head_unchanged=True)
    (output/"expert_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--valid", type=int, default=600)
    parser.add_argument("--updates", type=int, default=500)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with lock(args.output/".expert.lock"):
        if (args.output/"pretrained.json").exists():
            raise ValueError("Expert output already exists")
        fit(args.output, device_for(args.device), args.teacher, args.train, args.valid, args.updates)


if __name__ == "__main__":
    main()
