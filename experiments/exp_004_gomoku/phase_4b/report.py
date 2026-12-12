"""Aggregate fixed-position and match metrics without pooling different budgets/openings."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from ..phase_4a.pilot import write_csv
from .pilot import BUDGETS, EXTERNAL, RESULTS
from .variants import ROLLOUTS

COLORS = ("#426280", "#007c72", "#a33f27")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def med(rows, metric):
    data = [float(row[metric]) for row in rows if row[metric] != ""]
    return median(data) if data else None


def fixed_summary(rows):
    result = []
    for budget in BUDGETS:
        for variant in ROLLOUTS:
            members = [row for row in rows if row["variant"] == variant and int(row["budget"]) == budget]
            metrics = {f"median_{key}": med(members, key) for key in
                       ("seconds", "simulations_per_second", "mean_rollout_length", "rollout_seconds_per_ply",
                        "rollout_seconds_per_simulation", "seconds_per_simulation", "root_coverage")}
            metrics["median_called_rollout_length"] = median(
                int(row["rollout_plies"]) / int(row["rollout_calls"]) for row in members if int(row["rollout_calls"]))
            metrics["median_simulation_plies"] = median(
                (int(row["rollout_plies"]) + sum(int(d) * n for d, n in
                                               json.loads(row["tree_depth_distribution"]).items())) / budget
                for row in members)
            for kind, field in (("win", "win_hit"), ("block", "block_hit")):
                eligible = [row for row in members if row[field] != ""]
                correct = [json.loads(row["correct_action_stats"]).values() for row in eligible]
                best = [min(actions, key=lambda a: a["rank"]) for actions in correct]
                metrics.update({f"{kind}_hits": sum(int(row[field]) for row in eligible),
                                f"{kind}_cases": len(eligible),
                                f"{kind}_median_rank": median(a["rank"] for a in best),
                                f"{kind}_median_visits": median(a["visits"] for a in best)})
                visited = [a["q"] for a in best if a["visits"]]
                metrics[f"{kind}_visited_q_median"] = median(visited) if visited else None
            result.append(dict(budget=budget, variant=variant, decisions=len(members), **metrics))
    return result


def efficiency(rows):
    def group_key(row):
        return row["opening"], row["budget"], row["time_limit"], row["variant"]

    for key, group in groupby(sorted(rows, key=group_key), key=group_key):
        opening, budget, time_limit, variant = key
        members = list(group)
        samples = [int(row["simulations"]) for row in members if row["simulations"]]
        times = [float(row["seconds"]) for row in members]
        over = ([max(0, elapsed - float(time_limit)) for elapsed in times]
                if time_limit and variant in ROLLOUTS else [])
        yield dict(opening=opening, budget=int(budget), time_limit=time_limit, variant=variant,
                   game_count=len({row["game"] for row in members}), decisions=len(members),
                   total_seconds=sum(times), median_seconds=median(times), p90_seconds=np.percentile(times, 90),
                   total_simulations=sum(samples) if samples else None,
                   median_simulations=median(samples) if samples else None,
                   median_simulations_per_second=med(members, "simulations_per_second"),
                   median_rollout_length=med(members, "mean_rollout_length"),
                   deadline_stops=sum(row["timeout"] == "True" for row in members),
                   cap_limited=sum(row["cap_limited"] == "True" for row in members),
                   fallbacks=sum(row["fallback"] == "True" for row in members),
                   max_seconds_over_limit=max(over) if over else None)


def plot(summary, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
    specifications = (
        (axes[0, 0], "median_seconds", "Median decision time (s)", None),
        (axes[0, 1], "median_called_rollout_length", "Median mean length of completed rollouts", None),
        (axes[1, 0], "win", "Immediate wins found", "win_cases"),
        (axes[1, 1], "block", "Unique blocks found", "block_cases"),
    )
    for policy, color in zip(ROLLOUTS, COLORS, strict=True):
        rows = [row for row in summary if row["variant"] == policy]
        for ax, metric, title, denominator in specifications:
            data = [row[metric + "_hits"] / row[denominator] for row in rows] if denominator else [
                row[metric] for row in rows]
            ax.plot(BUDGETS, data, color=color, marker="o", label=policy)
            ax.set(title=title, xscale="log", xticks=BUDGETS, xticklabels=BUDGETS)
            ax.minorticks_off()
            ax.grid(axis="y", alpha=.25)
            if denominator:
                ax.set_ylim(-.05, 1.05)
    axes[0, 0].legend()
    axes[1, 0].set_xlabel("Simulations per decision")
    axes[1, 1].set_xlabel("Simulations per decision")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_matches(wdl, output):
    opponents = (*ROLLOUTS, *EXTERNAL)
    labels = ("Random MCTS", "Tactical MCTS", "Pattern MCTS", "Tactical", "Pattern Heuristic")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, seconds, title in zip(axes, ("", "0.5"), ("256 simulations/turn", "0.5 s/turn"), strict=True):
        rows = {(row["variant"], row["opponent"]): row for row in wdl
                if row["opening"] == "middle" and row["time_limit"] == seconds
                and (seconds or row["budget"] == "256")}
        matrix = np.full((len(ROLLOUTS), len(opponents)), np.nan)
        for r, variant in enumerate(ROLLOUTS):
            for c, opponent in enumerate(opponents):
                if (variant, opponent) in rows:
                    row = rows[variant, opponent]
                    w, d, l = (int(row[k]) for k in "WDL")
                    matrix[r, c] = (w + d / 2) / (w + d + l)
                    ax.text(c, r, f"{w}–{d}–{l}", ha="center", va="center", fontsize=10)
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Greens", alpha=.55)
        ax.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(ROLLOUTS)),
               yticklabels=labels[:len(ROLLOUTS)], title=title)
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle("Middle opening · Two games per cell · Win–Draw–Loss for row policy")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    fixed = fixed_summary(read_csv(args.results / "fixed.csv"))
    write_csv(args.results / "fixed_summary.csv", fixed)
    plot(fixed, args.results / "fixed.png")
    decisions = args.results / "decisions.csv"
    if decisions.exists():
        write_csv(args.results / "efficiency.csv", list(efficiency(read_csv(decisions))))
        plot_matches(read_csv(args.results / "wdl.csv"), args.results / "matches.png")


if __name__ == "__main__":
    main()
