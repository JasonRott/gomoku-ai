"""Publish small reproducible Phase 5 metrics without checkpoint binaries."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import shutil
from statistics import mean

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from ..phase_4a.pilot import write_csv
from .curriculum import FAMILIES, INIT_SEED, SCHEDULE, held_out_keys


def records(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]


def cost_rows(rounds, games, checkpoint_seconds, config):
    last = rounds[-1]
    family_sizes = defaultdict(list)
    for game in games:
        family_sizes[game["opening"]["family"]].append(game["positions"])
    mix = [.3*a + .3*b + .4*c for a, b, c in zip(*SCHEDULE.values(), strict=True)]
    projected_plies = sum(p*mean(family_sizes[f]) for f, p in zip(FAMILIES, mix, strict=True))
    seconds_per_position = last["selfplay_seconds"]/last["transitions"]
    seconds_per_update = last["update_seconds"]/last["updates"]
    overhead = (last["active_seconds"] - last["selfplay_seconds"] - last["update_seconds"] + checkpoint_seconds)
    for n in (1000, 5000, 10000):
        positions = n * projected_plies
        updates = max(0, positions-config["warmup"]) * config["replay_ratio"] / config["batch"]
        sec = positions * seconds_per_position + updates * seconds_per_update + overhead*n/last["games"]
        yield dict(games=n, projected_positions=round(positions), projected_updates=round(updates),
                   stage_a_measured_hours=(last["active_seconds"]+checkpoint_seconds)*n/last["games"]/3600,
                   curriculum_mix_hours=sec/3600, measured_seconds_per_selfplay_position=seconds_per_position,
                   measured_seconds_per_update=seconds_per_update)


def plot(rounds, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    x = [r["games"] for r in rounds]
    for key, label in (("policy_loss", "Policy CE"), ("value_loss", "Value MSE"), ("l2_loss", "L2 penalty")):
        points = [(g, r[key]) for g, r in zip(x, rounds, strict=True) if r[key] is not None]
        if points:
            axes[0].plot(*zip(*points), marker="o", label=label)
    axes[0].legend()
    axes[0].set(title="Minibatch losses after warm-up", xlabel="Committed games", ylabel="Mean round loss")
    axes[1].plot(x, [r["buffer"] for r in rounds], marker="o", color="#007c72", label="Buffer positions")
    axes[1].axhline(2048, color="#996043", linestyle="--", label="Warm-up")
    axes[1].legend()
    axes[1].set(title="Replay occupancy", xlabel="Committed games", ylabel="Positions")
    for ax in axes:
        ax.grid(axis="y", alpha=.25)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def pilot_wdl(path):
    with path.open(encoding="utf-8", newline="") as source:
        games = list(csv.DictReader(source))
    counts = Counter()
    for r in games:
        opponent = r["white"] if r["black"] == "Pilot PUCT" else r["black"]
        result = "D" if r["winner_policy"] == "Draw" else "W" if r["winner_policy"] == "Pilot PUCT" else "L"
        counts[opponent, r["opening"], result] += 1
    return [dict(opponent=opponent, opening=opening,
                 **{v: counts[opponent, opening, v] for v in "WDL"})
            for opponent, opening in dict.fromkeys(key[:2] for key in counts)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "profile", "evaluation", "output"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p.add_argument("--selection-profile", type=Path, help="Optional preliminary batching run")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.run/"latest.json").read_text(encoding="utf-8"))
    cfg = manifest["metadata"]["config"]
    rounds, games = (records(a.run / name) for name in ("training.jsonl", "games.jsonl"))
    logs = sorted((a.run/"attempts").glob("*/stdout.log"))
    stdout = "\n".join(log.read_text(encoding="utf-8") for log in logs)
    stderr = "\n".join(log.with_name("stderr.log").read_text(encoding="utf-8") for log in logs)
    save_seconds = sum(map(float, re.findall(r"Saved \S+ in ([\d.]+)s", stdout)))
    for name, text in (("stdout.txt", stdout), ("stderr.txt", stderr)):
        (a.output/name).write_text(text, encoding="utf-8")
    config = dict(**manifest["metadata"], initialization_seed=INIT_SEED, checkpoint_save_seconds=save_seconds,
                  nonempty_holdout_d4_classes=len(held_out_keys()), checkpoint_sha256=manifest["sha256"],
                  checkpoints=[dict(name=path.stem, **json.loads(path.read_text(encoding="utf-8"))["sha256"])
                               for path in sorted(a.run.glob("transition_*.json"))])
    (a.output/"config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    for folder, names in ((a.run, ("training.jsonl", "games.jsonl")), (a.profile, ("batch.csv",)),
                          (a.evaluation, ("frozen_search.csv", "games.csv"))):
        for name in names:
            shutil.copyfile(folder/name, a.output/("evaluation_games.csv" if folder == a.evaluation and name == "games.csv" else name))
    if a.selection_profile:
        shutil.copyfile(a.selection_profile/"batch.csv", a.output/"batch_selection.csv")
    write_csv(a.output/"evaluation_wdl.csv", pilot_wdl(a.output/"evaluation_games.csv"))
    write_csv(a.output/"cost_projection.csv", list(cost_rows(rounds, games, save_seconds, cfg)))
    plot(rounds, a.output/"learning_curves.png")


if __name__ == "__main__":
    main()
