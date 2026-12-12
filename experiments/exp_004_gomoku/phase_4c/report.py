"""Summarize paired Q errors, empirical costs, tactics and WDL."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from ..phase_4a.pilot import write_csv
from .cases import THREAT_CASES
from .pilot import BUDGETS, RESULTS
from .variants import VARIANTS

TACTIC_FIELDS = ("win_opportunity", "win_hit", "block_opportunity", "block_hit", "multiple_threat", "best_effort_hit")
MAIN = ("C0", "C1", "C2")
COLORS = {"C0": "#456582", "C1": "#a85729", "C2": "#008371"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def metric(rows, key, stat=median):
    values = [float(r[key]) for r in rows if r[key] != ""]
    return stat(values) if values else None


def summed_flags(rows, keys):
    return {key: sum(row[key] == "True" for row in rows) for key in keys}


def fixed_summary(fixed):
    for budget in BUDGETS:
        for variant in VARIANTS:
            rows = [r for r in fixed if int(r["budget"]) == budget and r["variant"] == variant]
            active = [r for r in rows if r["exact"] == "False" and not
                      any(r[k] == "True" for k in ("win_opportunity", "block_opportunity", "multiple_threat"))]
            removed = sum(int(r["candidate_edges_removed"]) for r in active)
            before = sum(int(r["tree_candidates_before"]) for r in active)
            yield dict(budget=budget, variant=variant, decisions=len(rows), quiet_decisions=len(active),
                       **summed_flags(rows, ("exact", "timeout", "fallback", *TACTIC_FIELDS)),
                       correct_loss_proofs=sum(r["exact_value"] == "-1.0" and r["multiple_threat"] == "True"
                                               for r in rows),
                       median_seconds=metric(rows, "seconds"), median_quiet_seconds=metric(active, "seconds"),
                       median_exact_seconds=metric([r for r in rows if r["exact"] == "True"], "seconds"),
                       quiet_median_depth=metric(active, "tree_depth"),
                       quiet_median_rollout_length=metric(active, "mean_rollout_length"),
                       exact_leaves=sum(int(r["exact_leaves"]) for r in active),
                       terminal_leaves=sum(int(r["board_terminal_leaves"]) for r in active),
                       quiet_tree_checks=sum(int(r["in_tree_checks"]) for r in active),
                       quiet_filtered_nodes=sum(int(r["filtered_nodes"]) for r in active),
                       quiet_candidates_removed=removed, quiet_candidates_before=before,
                       quiet_candidate_reduction=removed / before if before else None)


def loss_comparison(rows):
    index = {(r["position"], r["seed"], r["budget"], r["variant"]): r for r in rows}
    for baseline, filtered in (("C1", "C2"), ("R1", "R2")):
        for name in THREAT_CASES:
            for budget in BUDGETS:
                for seed in (404, 405, 406):
                    key = (name, str(seed), str(budget))
                    a, b = (json.loads(index[(*key, variant)]["losing_q"]) for variant in (baseline, filtered))
                    for move in sorted(a.keys() & b.keys(), key=int):
                        if a[move]["visits"] and b[move]["visits"]:
                            yield dict(position=name, budget=budget, seed=seed, baseline=baseline, filtered=filtered,
                                       action=int(move), baseline_visits=a[move]["visits"], filtered_visits=b[move]["visits"],
                                       baseline_error=a[move]["error"], filtered_error=b[move]["error"],
                                       error_delta=b[move]["error"] - a[move]["error"])


def match_summary(decisions):
    groups = defaultdict(list)
    for row in decisions:
        groups[row["opening"], row["budget"], row["time_limit"], row["variant"]].append(row)
    for (opening, budget, time_limit, variant), group in sorted(groups.items()):
        observed = [r for r in group if r["exact"] == "False"]
        cap = [r for r in observed if r["simulations"] and time_limit]
        flags = summed_flags(group, ("exact", "timeout", "fallback", *TACTIC_FIELDS))
        yield dict(opening=opening, budget=budget, time_limit=time_limit, variant=variant, decisions=len(group),
                   games=len({r["game"] for r in group}), **flags, exact_rate=flags["exact"] / len(group),
                   median_seconds=metric(group, "seconds"), median_searched_seconds=metric(observed, "seconds"),
                   median_simulations=metric(group, "simulations"), median_searched_simulations=metric(observed, "simulations"),
                   total_seconds=metric(group, "seconds", sum),
                   worst_overrun_seconds=max((max(0., float(r["seconds"]) - float(time_limit)) for r in cap), default=None))


def plot_fixed(summary, loss, path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    metrics = ((axes[0, 0], "median_quiet_seconds", "Median decision seconds · quiet roots"),
               (axes[0, 1], "quiet_median_depth", "Median mean tree depth · quiet roots"),
               (axes[1, 0], "quiet_median_rollout_length", "Median rollout plies · actual calls"))
    for variant in MAIN:
        values = [r for r in summary if r["variant"] == variant]
        for ax, key, title in metrics:
            ax.plot(BUDGETS, [r[key] for r in values], color=COLORS[variant], marker="o", label=variant,
                    linestyle="--" if variant == "C1" else "-")
            ax.set_title(title)
    ax = axes[1, 1]
    matched = [r for r in loss if r["baseline"] == "C1"]
    for variant, field in (("C1", "baseline_error"), ("C2", "filtered_error")):
        ax.plot(BUDGETS, [mean(r[field] for r in matched if r["budget"] == budget) for budget in BUDGETS],
                color=COLORS[variant], marker="o", label=variant)
    ax.set_title("Matched Q error · two quiet roots")
    for ax in axes.flat:
        ax.set(xscale="log", xticks=BUDGETS, xticklabels=BUDGETS)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
        ax.grid(axis="y", alpha=.25)
        ax.minorticks_off()
    for ax in axes[1]:
        ax.set_xlabel("Simulations per decision")
    axes[0, 0].legend()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_wdl(wdl, path):
    openings = ("middle", "split", "corner")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    pairs = (("C1", "C0"), ("C2", "C0"), ("C2", "C1"))
    for ax, time, title in zip(axes, ("", "0.5"), ("256 simulations", "0.5 seconds"), strict=True):
        matrix = np.empty((3, 3))
        for i, name in enumerate(openings):
            for j, (variant, opponent) in enumerate(pairs):
                row = next(r for r in wdl if r["opening"] == name and r["variant"] == variant
                           and r["opponent"] == opponent and r["time_limit"] == time
                           and (time or r["budget"] == "256"))
                w, d, l = (int(row[k]) for k in "WDL")
                matrix[i, j] = (w + d / 2) / (w + d + l)
                ax.text(j, i, f"{w}–{d}–{l}", ha="center", va="center")
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Greens", alpha=.55)
        ax.set(xticks=range(3), xticklabels=[f"{a} vs {b}" for a, b in pairs], yticks=range(3),
               yticklabels=openings, title=title)
        ax.tick_params(axis="x", labelrotation=24)
    fig.suptitle("Win–draw–loss for first-named policy · Two games per cell")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    fixed = read_csv(args.results / "fixed.csv")
    summary, loss = list(fixed_summary(fixed)), list(loss_comparison(fixed))
    write_csv(args.results / "fixed_summary.csv", summary)
    write_csv(args.results / "paired_loss.csv", loss)
    plot_fixed(summary, loss, args.results / "fixed.png")
    if (args.results / "decisions.csv").exists():
        write_csv(args.results / "efficiency.csv", list(match_summary(read_csv(args.results / "decisions.csv"))))
        plot_wdl(read_csv(args.results / "wdl.csv"), args.results / "wdl.png")


if __name__ == "__main__":
    main()
