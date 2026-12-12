"""Generate compact formal-training artifacts without loading PyTorch."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from ..phase_4a.pilot import write_csv
from .curriculum import FAMILIES
from .formal_audit import audit, audit_evaluation, read_jsonl

CHECKPOINTS = (0, 100, 300, 600, 1000)
DEFENSES = ("unique_block", "white_horizontal_gap_block")
COLORS = ("#285786", "#a84931", "#008171", "#7d5c9a")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def grouped(rows, keys):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in keys)].append(row)
    return result.items()


def median_column(rows, field):
    entries = [float(r[field]) for r in rows if r[field] != ""]
    return median(entries) if entries else None


def fixed_summary(rows):
    metrics = ("prior_entropy", "visit_entropy", "root_coverage", "revisits", "mean_depth",
               "seconds", "top1_visits", "top5_visits")
    for key, group in grouped(rows, ("checkpoint", "budget", "timing", "kind")):
        p, b, timing, kind = key
        raw = [int(r["raw_hit"]) for r in group if r["raw_hit"]]
        search = [int(r["search_hit"]) for r in group if r["search_hit"]]
        yield dict(checkpoint=int(p), budget=int(b), timing=timing, kind=kind, cases=len(group),
                   accuracy_examples=len(raw), raw_hits=sum(raw), search_hits=sum(search),
                   raw_accuracy=sum(raw)/len(raw) if raw else None,
                   search_accuracy=sum(search)/len(search) if search else None,
                   raw_best_effort=sum(int(r["raw_best_effort"]) for r in group if r["raw_best_effort"]),
                   search_best_effort=sum(int(r["search_best_effort"]) for r in group if r["search_best_effort"]),
                   **{field: median_column(group, field) for field in metrics})


def defense_rows(rows):
    for row in rows:
        if row["case"] in DEFENSES and row["timing"] == "batch":
            targets = json.loads(row["correct"])
            assert len(targets) == 1
            (move, scores), = targets.items()
            yield dict(checkpoint=int(row["checkpoint"]), budget=int(row["budget"]), case=row["case"],
                       move=move, raw_action=row["raw_action"], action=row["action"], **scores)


def value_summary(rows):
    groups = defaultdict(list)
    for r in rows:
        p, source = r["checkpoint"], r["source"]
        for phase, side in (("all", "all"), (r["phase"], "all"), ("all", r["side"]), (r["phase"], r["side"])):
            groups[p, source, phase, side].append(r)
    for (p, source, phase, side), group in groups.items():
        values = [float(r["value"]) for r in group]
        targets = [int(r["target"]) for r in group]
        yield dict(checkpoint=int(p), source=source, phase=phase, side=side, n=len(group),
                   win=targets.count(1), draw=targets.count(0), loss=targets.count(-1),
                   mean_target=mean(targets), mean_value=mean(values), bias=mean(float(r["residual"]) for r in group),
                   mse=mean(float(r["squared_error"]) for r in group), value_min=min(values), value_max=max(values),
                   value_p10=np.percentile(values, 10), value_p50=median(values), value_p90=np.percentile(values, 90))


def calibration(rows):
    for (p, source), group in grouped(rows, ("checkpoint", "source")):
        bins = np.linspace(-1, 1, 11)
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            members = [r for r in group if lo <= float(r["value"]) < hi or
                       (hi == 1 and float(r["value"]) == 1)]
            if members:
                yield dict(checkpoint=int(p), source=source, n=len(members), lower=lo, upper=hi,
                           mean_value=mean(float(r["value"]) for r in members),
                           mean_target=mean(int(r["target"]) for r in members))


def wdl_rows(games, detailed):
    keys = ("lane", "checkpoint", "subject", "opponent") + (("opening",) if detailed else ())
    for group_key, group in grouped(games, keys):
        wdl = Counter(int(row["subject_reward"]) for row in group)
        yield dict(zip(keys, group_key, strict=True), games=len(group), W=wdl[1], D=wdl[0], L=wdl[-1],
                   score=(wdl[1]+wdl[0]*.5)/len(group))


def efficiency(rows):
    for (lane, opening, policy), group in grouped(rows, ("lane", "opening", "policy")):
        yield dict(lane=lane, opening=opening, policy=policy, decisions=len(group),
                   total_simulations=sum(int(r["simulations"]) for r in group),
                   exact_moves=sum(r["exact"] == "True" for r in group),
                   median_seconds=median_column(group, "seconds"),
                   p90_seconds=np.percentile([float(r["seconds"]) for r in group], 90))


def stage_efficiency(rounds):
    by_stage = defaultdict(list)
    for row in rounds:
        by_stage[next(iter(row["stages"]))].append(row)
    for label, group in by_stage.items():
        positions = sum(r["added"] for r in group)
        seconds = sum(r["round_selfplay_seconds"] for r in group)
        games = sum(r["stages"][label] for r in group)
        yield dict(stage=label, games=games, positions=positions, positions_per_game=positions/games,
                   training_seconds=sum(r["round_seconds"] for r in group), selfplay_seconds=seconds,
                   positions_per_second=positions/seconds, simulations_per_second=128*positions/seconds,
                   effective_batch=sum(r["inference"]["evaluations"] for r in group) /
                   sum(r["inference"]["calls"] for r in group),
                   **{f"{family.lower()}_{unit}": sum(r[key].get(family, 0) for r in group)
                      for family in FAMILIES for unit, key in (("games", "initial_families"),
                                                               ("positions", "family_positions"))})


def save_plot(fig, output, name):
    for ax in fig.axes:
        ax.grid(axis="y", alpha=.25)
    fig.savefig(output/name, dpi=160)
    plt.close(fig)


def training_plots(rounds, output):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), layout="constrained")
    games = [r["games"] for r in rounds]
    for ax, x, xlabel in ((axes[0, 0], "games", "Games"), (axes[0, 1], "transitions", "Positions")):
        for key, label in (("policy_loss", "Policy CE"), ("value_loss", "Value MSE"), ("l2_loss", "L2")):
            data = [(r[x], r[key]) for r in rounds if r[key] is not None]
            if data:
                ax.plot(*zip(*data), label=label)
        ax.set(xlabel=xlabel, title="Round minibatch losses")
    axes[0, 0].legend()
    axes[0, 2].plot(games, [r["updates"] for r in rounds], color=COLORS[0])
    axes[0, 2].set(xlabel="Games", title="Cumulative gradient updates")
    axes[1, 0].plot(games, [r["buffer"] for r in rounds], label="Occupancy")
    axes[1, 0].plot(games, [r["evictions"] for r in rounds], label="Evictions")
    axes[1, 0].set(xlabel="Games", title="FIFO Replay")
    axes[1, 0].legend()
    for key, label in (("buffer_age_0_50_90_100", "Buffer"), ("sample_age_0_50_90_100", "Sampled")):
        data = [(r["games"], *r[key]) for r in rounds if r[key] is not None]
        x, _, p50, p90, _ = zip(*data)
        axes[1, 1].plot(x, p50, label=label+" median")
        axes[1, 1].plot(x, p90, linestyle="--", label=label+" p90")
    axes[1, 1].set(xlabel="Games", title="Replay age (positions)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 2].stackplot(games, *[[r["replay_composition"]["stage"].get(stage, 0)/r["buffer"]
                                   for r in rounds] for stage in "ABC"], labels=list("ABC"))
    axes[1, 2].set(xlabel="Games", title="Replay stage composition", ylim=(0,1))
    axes[1, 2].legend()
    save_plot(fig, output, "training_curves.png")

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, key, label in ((axes[0, 0], "initial_families", "Games per round"),
                           (axes[0, 1], "family_positions", "Positions per round")):
        ax.stackplot(games, *[[r[key].get(f, 0) for r in rounds] for f in FAMILIES], labels=FAMILIES, colors=COLORS[:3])
        ax.set(title=label, xlabel="Games")
    axes[0, 0].legend()
    axes[1, 0].plot(games, [r["selfplay_seconds"]/60 for r in rounds], label="Self-play")
    axes[1, 0].plot(games, [r["active_seconds"]/60 for r in rounds], label="Active training")
    axes[1, 0].set(title="Cumulative training time", xlabel="Games", ylabel="Minutes")
    axes[1, 0].legend()
    axes[1, 1].plot(games, [r["positions_per_s"] for r in rounds], label="Positions/s")
    axes[1, 1].plot(games, [r["inference"]["evaluations"]/r["inference"]["calls"] for r in rounds], label="Effective batch")
    axes[1, 1].set(title="Self-play efficiency", xlabel="Games")
    axes[1, 1].legend()
    save_plot(fig, output, "curriculum_cost.png")


def evaluation_plots(fixed, defense, value, cal, wdl, fixed_rows, output, checkpoints=CHECKPOINTS):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
    for ax, target in zip(axes[0], ("win", "block"), strict=True):
        group = sorted((r for r in fixed if r["budget"] == 128 and r["timing"] == "batch" and r["kind"] == target),
                       key=lambda r:r["checkpoint"])
        for field, label in (("raw_accuracy", "Raw policy"), ("search_accuracy", "PUCT-128")):
            ax.plot(checkpoints, [r[field] for r in group], marker="o", label=label)
        ax.set(title=f"{'Immediate win' if target == 'win' else 'Necessary defense'} · n={group[0]['cases']}",
               xlabel="Checkpoint games", ylim=(-.04,1.04))
    axes[0, 0].legend()
    for ax, name in zip(axes[1], DEFENSES, strict=True):
        group = sorted((r for r in defense if r["budget"] == 128 and r["case"] == name), key=lambda r:r["checkpoint"])
        ax.plot(checkpoints, [r["prior_rank"] for r in group], marker="o", label="Prior rank")
        ax.plot(checkpoints, [r["search_rank"] for r in group], marker="o", label="Search rank")
        ax.set(title=name.replace("_", " "), xlabel="Checkpoint games", ylabel="Rank (1 is highest)")
        ax.invert_yaxis()
    axes[1, 0].legend()
    save_plot(fig, output, "tactics_search.png")

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for source, label in (("exact_tactical", "Exact tactical"), ("frozen_outcome", "Frozen outcome")):
        group = sorted((r for r in value if r["source"] == source and r["phase"] == r["side"] == "all"),
                       key=lambda r:r["checkpoint"])
        for ax, key, title in ((axes[0], "mse", "Value MSE"), (axes[1], "bias", "Signed value bias")):
            ax.plot(checkpoints, [r[key] for r in group], marker="o", label=label)
            ax.set(title=title, xlabel="Checkpoint games")
    axes[0].legend(fontsize=8)
    axes[2].plot((-1,1), (-1,1), color="#777", linestyle="--")
    for p in ((0, 1000, checkpoints[-1]) if checkpoints[-1] > 1000 else (0, 300, 1000)):
        bins = [r for r in cal if r["checkpoint"] == p and r["source"] == "frozen_outcome"]
        axes[2].scatter([r["mean_value"] for r in bins], [r["mean_target"] for r in bins],
                        s=[10+min(100, r["n"]) for r in bins], label=f"AZ-{p}")
    axes[2].set(title="Frozen-outcome calibration", xlabel="Mean predicted value", ylabel="Mean signed outcome",
                xlim=(-1.05,1.05), ylim=(-1.05,1.05))
    axes[2].legend(fontsize=8)
    save_plot(fig, output, "value_calibration.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), layout="constrained")
    for opponent in dict.fromkeys(r["opponent"] for r in wdl if r["lane"] == "external"):
        group = sorted((r for r in wdl if r["lane"] == "external" and r["opponent"] == opponent),
                       key=lambda r:int(r["checkpoint"]))
        axes[0].plot(checkpoints, [r["score"] for r in group], marker="o", label=opponent)
    axes[0].set(title="Paired checkpoint progress · 6 games per point", xlabel="Checkpoint games",
                ylabel="Win + half draw rate", ylim=(-.05,1.05))
    axes[0].legend(fontsize=8)
    budgets = (64,128,256)
    time = [median(float(r["seconds"]) for r in fixed_rows if r["timing"] == "single" and int(r["budget"]) == b
                   and int(r["checkpoint"]) == checkpoints[-1]) for b in budgets]
    axes[1].bar(list(map(str,budgets)), time, color=COLORS[0])
    axes[1].set(title="Final checkpoint · single-board cost", xlabel="Simulations", ylabel="Median seconds")
    save_plot(fig, output, "checkpoint_progress.png")


def extension_manifests(run, history, manifests, rounds, games):
    original = json.loads((history/"checkpoint_manifest.json").read_text(encoding="utf-8"))
    source = json.loads((run/"source_1000.json").read_text(encoding="utf-8"))
    if (source != original["latest"] or rounds[:50] != read_jsonl(history/"training.jsonl")
            or games[:1000] != read_jsonl(history/"selfplay_games.jsonl")):
        raise ValueError("Extension source or committed training history differs from the published run")
    new_milestones = sorted(c["metadata"]["stats"]["games"] for name, c in manifests.items()
                            if name.startswith("transition_"))
    if new_milestones != list(range(1020, 4001, 20)):
        raise ValueError("Missing extension milestones")
    for name, manifest in manifests.items():
        for suffix in ("model.pt", "resume.pt"):
            filename = f"{name}.{suffix}"
            with (run/filename).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != manifest["sha256"][filename]:
                    raise ValueError(f"Checkpoint hash mismatch: {filename}")
        if manifest["metadata"]["config"] != source["metadata"]["config"]:
            raise ValueError(f"Formal hyperparameters changed at {name}")
    return {name: c for name, c in original.items() if name.startswith("transition_")} | {
        "source_1000": source,
    } | manifests


def extension_diagnostics(rounds, games, fixed, output, checkpoints):
    search = []
    metrics = ("prior_entropy", "visit_entropy", "root_coverage", "revisits", "mean_depth", "top1_visits",
               "top5_visits", "seconds")
    for (p, b, timing), group in grouped(fixed, ("checkpoint", "budget", "timing")):
        search.append(dict(checkpoint=int(p), budget=int(b), timing=timing, boards=len(group),
                           **{k: median_column(group, k) for k in metrics}))
    write_csv(output/"search_diagnostics.csv", search)
    by_games = []
    costs = []
    sides = read_csv(output/"selfplay_tactics_by_side.csv")
    for lo, hi in zip(checkpoints[:-1], checkpoints[1:], strict=True):
        played = games[lo:hi]
        segment = rounds[lo//20:hi//20]
        wins = Counter(g["winner"] for g in played)
        by_games.append(dict(start_game=lo+1, through_games=hi, games=len(played), black=wins[1],
                             draw=wins[0], white=wins[-1], black_share=wins[1]/len(played),
                             mean_plies=mean(len(g["moves"]) for g in played)))
        prof = [r["inference"] for r in segment]
        positions = sum(r["added"] for r in segment)
        seconds = sum(r["round_selfplay_seconds"] for r in segment)
        utilization = [r["gpu_utilization"] for r in segment if r["gpu_utilization"] is not None]
        costs.append(dict(start_game=lo+1, through_games=hi, positions=positions,
                          updates=sum(r["round_updates"] for r in segment),
                          active_seconds=sum(r["round_seconds"] for r in segment), selfplay_seconds=seconds,
                          positions_per_second=positions/seconds, simulations_per_second=128*positions/seconds,
                          effective_batch=sum(r["evaluations"] for r in prof)/sum(r["calls"] for r in prof),
                          neural_evaluations_per_second=sum(r["evaluations"] for r in prof)/seconds,
                          median_gpu_utilization=median(utilization) if utilization else None,
                          peak_memory_mib=max(r["peak_memory_mib"] for r in segment),
                          **{k: sum(r[k] for r in prof) for k in ("forward", "transfer", "encode", "bookkeeping")}))
    write_csv(output/"selfplay_outcomes.csv", by_games)
    write_csv(output/"training_efficiency_by_interval.csv", costs)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), layout="constrained")
    forms = [r for r in search if r["budget"] == 128 and r["timing"] == "batch"]
    axes[0, 0].plot([r["checkpoint"] for r in forms], [r["root_coverage"] for r in forms], marker="o")
    axes[0, 0].set(title="Median root coverage · PUCT-128", ylabel="Fraction of legal actions", ylim=(0, 1))
    for k, label in (("prior_entropy", "Prior"), ("visit_entropy", "Visits")):
        axes[0, 1].plot([r["checkpoint"] for r in forms], [r[k] for r in forms], marker="o", label=label)
    axes[0, 1].set(title="Median entropy · PUCT-128", ylabel="Nats")
    axes[0, 1].legend()
    axes[1, 0].plot([r["checkpoint"] for r in forms], [r["mean_depth"] for r in forms], marker="o")
    axes[1, 0].set(title="Median mean simulation depth", ylabel="Edges")
    for side, label in (("1", "Black"), ("-1", "White")):
        group = [r for r in sides if r["side"] == side and int(r["block_opportunities"])]
        axes[1, 1].plot([int(r["through_games"]) for r in group],
                        [int(r["block_hits"])/int(r["block_opportunities"]) for r in group], marker="o", label=label)
    axes[1, 1].set(title="Observed self-play · necessary defense", ylabel="Hit rate", ylim=(-.05, 1.05))
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.set_xlabel("Cumulative games")
        ax.axvline(1000, color="#666", linestyle=":", linewidth=1)
    save_plot(fig, output, "search_concentration.png")

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    x = [r["through_games"] for r in by_games]
    axes[0].plot(x, [r["black_share"] for r in by_games], marker="o")
    axes[0].axhline(.5, color="#666", linestyle=":")
    axes[0].set(title="Self-play black wins by interval", ylim=(0, 1), ylabel="Fraction")
    axes[1].plot(x, [r["mean_plies"] for r in by_games], marker="o")
    axes[1].set(title="Mean self-play game length", ylabel="Plies")
    for ax in axes:
        ax.set_xlabel("Interval ends at game")
    save_plot(fig, output, "selfplay_balance.png")


def report(run, evaluation, output, *, history=None):
    output.mkdir(parents=True, exist_ok=True)
    evaluation_config = json.loads((evaluation/"evaluation_config.json").read_text(encoding="utf-8"))
    checkpoints = tuple(sorted(map(int, evaluation_config["checkpoints"])))
    if (checkpoints[-1] > 1000) != (history is not None):
        raise ValueError("Extension reports require the published historical results")
    rounds, selfplay = audit(run, output, intervals=checkpoints[1:])
    for names, source in ((("training.jsonl", "games.jsonl"), run),
                           (("evaluation_config.json", "fixed.csv", "value.csv", "games.csv", "decisions.csv",
                             "holdout_games.csv"), evaluation)):
        for name in names:
            target = ("selfplay_games.jsonl" if source == run and name == "games.jsonl" else name)
            shutil.copyfile(source/name, output/target)
    manifests = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                 for pattern in ("transition_*.json", "recovery_[01].json", "latest.json") for p in run.glob(pattern)}
    if history is not None:
        manifests = extension_manifests(run, history, manifests, rounds, selfplay)
    (output/"checkpoint_manifest.json").write_text(json.dumps(manifests, indent=2)+"\n", encoding="utf-8")
    launchers = []
    for attempt in sorted(run.glob("attempts/*-launcher")):
        path = attempt/"launcher_exit.json"
        info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"exit_record_missing": True}
        launchers.append(dict(attempt=attempt.name, **info))
    attempts = sorted(run.glob("attempts/*/stdout.log"))
    stdout = "".join(p.read_text(encoding="utf-8") for p in attempts)
    stderr = "".join(p.with_name("stderr.log").read_text(encoding="utf-8") for p in attempts)
    repository = str(Path.cwd())
    local_run = str(run.resolve())
    for name, data in (("training_stdout.txt", stdout), ("training_stderr.txt", stderr),
                       ("launcher.txt", "".join(p.read_text(encoding="utf-8")
                                               for p in sorted(run.glob("attempts/*/launcher.log"))))):
        portable = data.replace(local_run, str(run)).replace(repository + "\\", "")
        (output/name).write_text(portable, encoding="utf-8")
    checkpoint_s = sum(map(float, re.findall(r"Saved \S+ in ([\d.]+)s", stdout)))
    recovery = run/"recovery_probe.json"
    evaluation_wall = evaluation/"evaluation_wall.json"
    config = dict(latest=manifests["latest"], launchers=launchers, checkpoint_write_and_verify_seconds=checkpoint_s,
                  recovery_probe=json.loads(recovery.read_text(encoding="utf-8-sig")) if recovery.exists() else None,
                  evaluation_wall=json.loads(evaluation_wall.read_text(encoding="utf-8-sig"))
                  if evaluation_wall.exists() else None)
    if history is not None:
        config.update(source=manifests["source_1000"], source_checkpoint="formal_1000/latest.resume.pt",
                      extension_games=3000, curriculum_budget=1000)
    (output/"training_config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf-8")
    if (evaluation/"evaluation.log").exists():
        shutil.copyfile(evaluation/"evaluation.log", output/"evaluation_log.txt")
    fixed_rows, values, games, decisions = [read_csv(output/f"{name}.csv") for name in ("fixed","value","games","decisions")]
    audit_evaluation(evaluation_config, fixed_rows, read_csv(output/"holdout_games.csv"), values, games, decisions)
    fixed, defense, val, cal = [list(x) for x in (fixed_summary(fixed_rows), defense_rows(fixed_rows),
                                                 value_summary(values), calibration(values))]
    wdl, detail = list(wdl_rows(games, False)), list(wdl_rows(games, True))
    for path, rows in (("fixed_summary", fixed), ("defense_ranks", defense), ("value_summary", val),
                       ("calibration", cal), ("wdl", wdl), ("wdl_by_opening", detail),
                       ("efficiency", list(efficiency(decisions))),
                       ("training_efficiency_by_stage", list(stage_efficiency(rounds)))):
        write_csv(output/f"{path}.csv", rows)
    training_plots(rounds, output)
    evaluation_plots(fixed, defense, val, cal, wdl, fixed_rows, output, checkpoints)
    if history is not None:
        extension_diagnostics(rounds, selfplay, fixed_rows, output, checkpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "evaluation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    args = parser.parse_args()
    if args.history and args.history.resolve() == args.output.resolve():
        parser.error("Use an output directory distinct from --history")
    report(args.run, args.evaluation, args.output, history=args.history)


if __name__ == "__main__":
    main()
