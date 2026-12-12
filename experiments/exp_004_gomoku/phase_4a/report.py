"""Render the comparison figure and print the paired pilot summaries."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .pilot import BUDGETS, RESULTS
from .variants import VARIANTS

COLORS = {"A": "#364b63", "B": "#007d74", "C": "#a04a23"}


def rows_from(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def matched(rows, **fields):
    return [row for row in rows if all(row[key] == str(val) for key, val in fields.items())]


def hit_rate(rows, field):
    flags = [int(row[field]) for row in rows if row[field]]
    return sum(flags), len(flags)


def plot(rows, output):
    fig, (branches, times, tactics) = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    positions = list(dict.fromkeys(row["position"] for row in rows))
    labels = [name.replace("_", " ") for name in positions]
    for variant, offset in (("A", -.18), ("B", .18)):
        branches.barh([i + offset for i in range(len(labels))],
                      [int(matched(rows, position=name, variant=variant)[0]["candidate_count"]) for name in positions],
                      height=.33, color=COLORS[variant], label="Full Legal" if variant == "A" else "Radius 2")
    branches.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Root candidates", title="Candidate space")
    branches.invert_yaxis()
    branches.legend(loc="lower right")

    for variant in VARIANTS:
        times.plot(BUDGETS, [median(float(row["seconds"]) for row in matched(rows, budget=n, variant=variant))
                             for n in BUDGETS], marker="o", color=COLORS[variant], label=variant)
        for field, linestyle in (("immediate_win_hit", "-"), ("necessary_block_hit", "--")):
            rates = [hit_rate(matched(rows, budget=n, variant=variant), field) for n in BUDGETS]
            tactics.plot(BUDGETS, [hits / total for hits, total in rates], linestyle=linestyle,
                         marker="o" if field == "immediate_win_hit" else "s", color=COLORS[variant])
    for ax in (times, tactics):
        ax.set_xscale("log", base=4)
        ax.set(xticks=BUDGETS, xticklabels=BUDGETS, xlabel="Simulations per decision")
        ax.minorticks_off()
        ax.grid(axis="y", alpha=.25)
    times.set(ylabel="Median seconds", title="Decision time")
    times.legend(title="Variant")
    tactics.set(ylim=(-.06, 1.06), ylabel="Hit rate", title="Immediate win / necessary block")
    tactics.plot([], [], color="black", marker="o", label="Win")
    tactics.plot([], [], color="black", linestyle="--", marker="s", label="Block")
    tactics.legend(loc="center right")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def summarize(rows):
    for budget in BUDGETS:
        for variant in VARIANTS:
            group = matched(rows, budget=budget, variant=variant)
            metrics = [median(float(row[field]) for row in group) for field in
                       ("seconds", "simulations_per_second", "root_coverage", "revisited_simulations", "mean_rollout_length")]
            win = hit_rate(group, "immediate_win_hit")
            block = hit_rate(group, "necessary_block_hit")
            print(budget, variant, *(f"{x:.3f}" for x in metrics), f"{win[0]}/{win[1]}", f"{block[0]}/{block[1]}")

    radius_max = {(row["position"], row["budget"], row["seed"]): row for row in matched(rows, variant="B")}
    changed = Counter()
    for row in matched(rows, variant="C"):
        reference = radius_max[row["position"], row["budget"], row["seed"]]
        assert row["root_visit_counts"] == reference["root_visit_counts"]
        assert row["root_q_values"] == reference["root_q_values"]
        if row["action"] != reference["action"]:
            changed[row["budget"]] += 1
    print("B/C action differences:", dict(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    rows = rows_from(args.results / "pilot.csv")
    summarize(rows)
    plot(rows, args.results / "pilot.png")
