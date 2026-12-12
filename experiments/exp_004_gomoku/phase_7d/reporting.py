"""Audit and export frozen Phase 7D cohorts and conditional rank sensitivity."""

import argparse
from collections import Counter, defaultdict
import csv
from gzip import GzipFile
import json
from pathlib import Path
import shutil
import sqlite3

from ..final_integration.ratings import RIDGE, SCALE, connected, design, solve
from ..final_integration.registry import REFERENCE, verified
from ..phase_4a.pilot import write_csv
from ..phase_7b.experiment import read, write
from ..phase_7c.reporting import comparisons, independent_games, matrix, ratings, summarize_moves
from .opening_audit import d4
from .strength_summary import render
from .tournament import validate


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def groups(db,stage):
    return [json.loads(payload) for payload, in db.execute("SELECT row FROM results WHERE kind=?",(stage,))]


def matchup(a,b):
    return tuple(sorted((a,b)))


def edge_sensitivity(raw):
    clean = independent_games(raw)
    blocks = defaultdict(set)
    for row,block in clean:
        blocks[matchup(row["black"],row["white"])].add(block)
    for edge,units in sorted(blocks.items()):
        if len(units) != 1:
            continue
        kept = [row for row,_ in clean if matchup(row["black"],row["white"])!=edge]
        ids = {row[c] for row in raw for c in ("black","white")}
        present = {row[c] for row in kept for c in ("black","white")}
        if ids!=present or not connected(kept,REFERENCE):
            yield dict(cohort=raw[0]["cohort"],omit_left=edge[0],omit_right=edge[1],connected=False,
                       strategy="",elo="",rank="")
            continue
        names,x,y = design(kept,REFERENCE)
        values = {k:1000+SCALE*b for k,b in zip(names,solve(x,y,RIDGE)[:-1],strict=True)}
        values[REFERENCE] = 1000.
        for i,(key,value) in enumerate(sorted(values.items(),key=lambda item:-item[1]),1):
            yield dict(cohort=raw[0]["cohort"],omit_left=edge[0],omit_right=edge[1],connected=True,
                       strategy=key,elo=value,rank=i)


def development_stats(rows):
    pairs = defaultdict(list)
    for row in rows:
        k = row["cohort"],matchup(row["black"],row["white"])
        pairs[k].append(row)
    for (cohort,(a,b)),games in sorted(pairs.items()):
        outcomes = Counter(r["winner"]*(1 if r["black"]==a else -1) for r in games)
        yield dict(cohort=cohort,left=a,right=b,n=len(games),wins=outcomes[1],draws=outcomes[0],losses=outcomes[-1],
                   unique=len({r["trajectory"] for r in games}),d4_unique=len({d4(r["moves"]) for r in games}),
                   seconds=sum(r["seconds"] for r in games))


def final_selection(config, scores):
    model = config["checkpoint"]
    challenger = f"new-{model}"
    frozen = f"{model}-pv"
    if config["variant"]=="S0":
        return dict(work_strategy=frozen,checkpoint=model,sha256=config["weights"][model]["sha256"],
                    variant="S0",backend="baseline",paired_score=None,conditional_95=None,
                    evidence_of_gain=False,decision_rule="Development retained the frozen configuration.")
    comparison, = [r for r in scores if r["cohort"]=="Stochastic" and
                   {r["left"],r["right"]}=={challenger,frozen}]
    gain = comparison["paired_score"]
    interval = comparison["score_lo"],comparison["score_hi"]
    if comparison["left"] != challenger:
        gain = 1-gain
        interval = (1-interval[1],1-interval[0]) if interval[0] is not None else (None,None)
    evidence = interval[0] is not None and float(interval[0]) > .5
    return dict(work_strategy=challenger if evidence else frozen,checkpoint=model,
                sha256=config["weights"][model]["sha256"],variant=config["variant"] if evidence else "S0",
                backend=config["backend"] if evidence else "baseline",baseline=frozen,
                paired_score=gain,conditional_95=interval,evidence_of_gain=evidence,
                decision_rule="Adopt a new search variant when the same-checkpoint paired interval excludes 0.5 in its favour. Otherwise retain the demonstrated frozen PV and report accelerator diagnostics separately.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    work,out = args.work,args.output
    out.mkdir(parents=True,exist_ok=True)
    config = read(work/"formal_config.json")
    with sqlite3.connect(work/"phase7d.sqlite3") as db:
        official = groups(db,"formal")
        dev = groups(db,"development")
    planned = [(r["cohort"],r["seed"],r["black"],r["white"]) for r in config["plan"]["jobs"]]
    actual = {(r["cohort"],r["seed"],r["black"],r["white"]):r for r in official}
    if set(planned)!=set(actual) or len(actual)!=len(official) or len(actual)!=len(planned):
        raise ValueError("Frozen schedule and completed game identities differ")
    official = [actual[key] for key in planned]
    for row in official+dev:
        validate(row)
    for artifact in config["config"]["weights"]:
        verified(artifact)
    games = csv_rows(work/"formal/games.csv")
    actions = csv_rows(work/"formal/decisions.csv")
    pairs = []
    checks = []
    counts = {}
    rankings = {}
    for cohort in ("Native","Stochastic","External"):
        pool = [row for row in official if row["cohort"]==cohort]
        league = list(ratings(pool))
        scores = list(comparisons(pool))
        for row in league:
            own = [r for r in pool if row["strategy"] in (r["black"],r["white"])]
            row["d4_unique"] = len({d4(r["moves"]) for r in own})
            row["resolution"] = ("Conditional" if row["resampled_blocks"]>=8 and row["rank_lo"] is not None else "Unresolved")
        for row in scores:
            rivals = [r for r in pool if matchup(r["black"],r["white"])==(row["left"],row["right"])]
            row["d4_unique"] = len({d4(r["moves"]) for r in rivals})
        filename = cohort.lower()
        rankings[cohort] = league
        write_csv(out/f"elo_{filename}.csv",league)
        write_csv(out/f"head_to_head_{filename}.csv",matrix(league,scores))
        pairs.extend(scores)
        checks.extend(edge_sensitivity(pool))
        counts[cohort] = dict(games=len(pool),seed_blocks=len({k for _,k in independent_games(pool)}),
                             unique=len({r["trajectory"] for r in pool}),d4_unique=len({d4(r["moves"]) for r in pool}),
                             outcomes=Counter(r["winner"] for r in pool),
                             seconds=sum(r["seconds"] for r in pool))
    write_csv(out/"matchups.csv",pairs)
    recommendation = final_selection(config["config"],pairs)
    write(out/"final_selection.json",recommendation)
    if checks:
        write_csv(out/"fixed_edge_sensitivity.csv",checks)
    efficiency = list(summarize_moves(games,actions))
    development = list(development_stats(dev))
    write_csv(out/"decision_efficiency.csv",efficiency)
    write_csv(out/"development_matchups.csv",development)
    for stage in ("formal","development"):
        dest = out/stage
        dest.mkdir(exist_ok=True)
        for name in ("games.csv","decisions.csv"):
            shutil.copyfile(work/stage/name,dest/name)
    attachments = ("positions.json","backend_equivalence.csv","backend_runs.csv","backend_summary.csv",
                   "backend_selection.json","inference_micro.csv","p0_runs.csv","runtime.json",
                   "classical_runs.csv","classical_selection.json",
                   "tactical_cases.json","tactical_runs.csv","rapfi.json",
                   "opening_audit.csv","opening_prefixes.csv","opening_summary.json","rapfi_history_status.csv",
                   "development_schedule.json","formal_config.json","formal_schedule.json","complete.json")
    for name in attachments:
        shutil.copyfile(work/name,out/name)
    if (work/"pipeline.json").exists():
        shutil.copyfile(work/"pipeline.json",out/"stage_times.json")
    if (work/"regression.log").exists():
        shutil.copyfile(work/"regression.log",out/"regression.txt")
    with (work/"proof_certificates.json").open("rb") as source, GzipFile(
            out/"proof_certificates.json.gz","wb",mtime=0) as archive:
        shutil.copyfileobj(source,archive)
    verification = dict(formal_games=len(official),development_games=len(dev),plies=len(actions),
                        independent_replay=len(official)+len(dev),
                        formal_proof_checks=sum(d["certificate"] is not None
                                                for row in official for d in row["decisions"]),
                        verified_weights=len(config["config"]["weights"]),cohorts=counts)
    write(out/"verification.json",verification)
    render(out/"final_strength.md",config,recommendation,counts,rankings,pairs,development,checks,efficiency,verification)


if __name__ == "__main__":
    main()
