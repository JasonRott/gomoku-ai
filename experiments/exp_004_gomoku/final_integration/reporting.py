"""Publish completed cohorts from a run or inspect an explicitly partial snapshot."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from ..phase_4a.pilot import write_csv
from ..phase_7b.experiment import read, write
from .ratings import leaderboard, deduplicate
from .registry import REFERENCE, STRATEGIES
from .tournament import COHORTS


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def summarize(games, decisions):
    by_game = {r["game"]:r for r in games}
    groups = defaultdict(list)
    for d in decisions:
        groups[by_game[d["game"]]["cohort"], d["policy"]].append(d)
    for (cohort, strategy), values in groups.items():
        def metric(key, fn=median):
            observed = [float(d[key]) for d in values if d[key] != ""]
            return fn(observed) if observed else None
        yield dict(cohort=cohort, strategy=strategy, moves=len(values), mean_ms=metric("seconds",mean)*1000,
                   median_ms=metric("seconds")*1000, median_nodes=metric("nodes"),
                   median_simulations=metric("simulations"), median_depth=metric("depth"),
                   median_neural_evals=metric("neural_evals"), max_overrun_ms=(metric("overrun",max) or 0)*1000,
                   direct=sum(d["direct"]=="True" for d in values), fallback=sum(d["fallback"]=="True" for d in values),
                   stops=dict(Counter(d["stop"] for d in values)))


def write_wdl(games, target):
    groups = defaultdict(list)
    for r,_ in deduplicate(games):
        for color, side, other in ((1,"black","white"),(-1,"white","black")):
            for view, label in (("all","all"),("color",side),("family",r["family"]),("opening",r["opening"])):
                groups[r[side],r[other],view,label].append((color*int(r["winner"]),r["trajectory"]))
    for (strategy,opponent,view,label), values in groups.items():
        count = Counter(n for n,_ in values)
        target.append(dict(cohort=games[0]["cohort"], strategy=strategy, opponent=opponent, view=view, label=label,
                           w=count[1], d=count[0], l=count[-1], n=len(values),
                           unique_games=len({fingerprint for _,fingerprint in values})))


def plot(board, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    strong = sorted((r for r in board if r["cohort"]=="Strong"),key=lambda r:r["elo"])
    for i,r in enumerate(strong):
        x=r["elo"]
        axes[0].scatter(x,i,s=18,color="#086b85")
        if r["lo"] is not None:
            axes[0].hlines(i,r["lo"],r["hi"],color="#086b85")
    axes[0].set_yticks(range(len(strong)),[r["label"] for r in strong],fontsize=7)
    axes[0].axvline(1000,linestyle=":",color="#666")
    axes[0].set(xlabel="Relative Elo",title=f"Strong · {COHORTS['Strong']:g} s / move")
    for cohort in ("Fast","Standard","Strong","Extended"):
        data=[r for r in board if r["cohort"]==cohort]
        axes[1].scatter([r["median_ms"] for r in data],[r["elo"] for r in data],label=cohort,alpha=.7)
    axes[1].set(xlabel="Median decision time (ms)",ylabel="Cohort-relative Elo",xscale="log",title="Strength and measured latency")
    axes[1].legend()
    fig.savefig(path,dpi=155)
    plt.close(fig)


def report(work, out, *, provisional=False):
    completion = read(work/"completion.json")
    if completion["stage"] not in {"main","all"} and not provisional:
        raise ValueError("A partial tournament can only be published as provisional")
    config = read(work/"config.json")
    games, decisions = rows(work/"games.csv"), rows(work/"decisions.csv")
    costs = list(summarize(games,decisions))
    costs_by = {(r["cohort"],r["strategy"]):r for r in costs}
    board, wdl = [], []
    for cohort in COHORTS:
        selected = [r for r in games if r["cohort"]==cohort]
        if not selected:
            continue
        write_wdl(selected,wdl)
        if cohort=="Fixed512":
            continue
        for r in leaderboard(selected,REFERENCE):
            strategy = r["strategy"]
            spec = STRATEGIES[strategy]
            cost = costs_by[cohort,strategy]
            board.append(dict(cohort=cohort,label=spec.label,checkpoint=spec.artifact,
                              seconds=COHORTS[cohort] if spec.searches else None,**r,
                              median_ms=cost["median_ms"],mean_ms=cost["mean_ms"],median_nodes=cost["median_nodes"],
                              median_simulations=cost["median_simulations"],median_depth=cost["median_depth"]))
    out.mkdir(parents=True,exist_ok=True)
    for name, values in (("leaderboard",board),("wdl",wdl),("efficiency",costs)):
        write_csv(out/f"{name}.csv",values)
    active_games = sum(float(r["seconds"]) for r in games)
    launcher = work/"launcher_exit.json"
    launch = read(launcher) if launcher.is_file() else {}
    elapsed = ((datetime.fromisoformat(launch["ended"])-datetime.fromisoformat(launch["began"])).total_seconds()
               if launch.get("ended") and launch.get("began") else None)
    write(out/"evaluation.json",dict(status="provisional" if provisional else "formal",
                                    counts=dict(Counter(r["cohort"] for r in games)),
                                    availability=dict.fromkeys((r["cohort"] for r in games),"published"),
                                    total_games=len(games), decisions=len(decisions),
                                    unique_games=len({r["trajectory"] for r in games}),
                                    measured_game_seconds=active_games,launcher_wall_seconds=elapsed))
    for file in ("games.csv","decisions.csv","config.json","screen_schedule.json","pilot_schedule.json","games_pilot.csv",
                 "decisions_pilot.csv","finals_schedule.json","extended_schedule.json"):
        source=work/file
        if source.is_file():
            (out/file).write_bytes(source.read_bytes())
    plot(board,out/"strength_latency.png")
    external=work/"rapfi"
    if (external/"games.csv").is_file():
        external_games=rows(external/"games.csv")
        external_decisions=rows(external/"decisions.csv")
        costs_external=summarize(external_games,external_decisions)
        write_csv(out/"rapfi_efficiency.csv",list(costs_external))
        external_wdl=[]
        for cohort in sorted({r["cohort"] for r in external_games}):
            write_wdl([r for r in external_games if r["cohort"]==cohort],external_wdl)
        write_csv(out/"rapfi_wdl.csv",external_wdl)
        for filename in ("games.csv","decisions.csv","rapfi_provenance.json"):
            artifact=external/filename
            target=filename if filename.startswith("rapfi_") else f"rapfi_{filename}"
            (out/target).write_bytes(artifact.read_bytes())


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--provisional",action="store_true")
    args = cli.parse_args()
    report(args.work,args.output,provisional=args.provisional)
