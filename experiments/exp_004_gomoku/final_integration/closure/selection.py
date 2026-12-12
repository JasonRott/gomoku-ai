"""Resume the frozen latest S2/S3 closure comparison and audit the result."""

import argparse
from collections import Counter
from dataclasses import asdict
import logging
from pathlib import Path
from shutil import copyfile
import sqlite3
from statistics import median

import numpy as np
import torch

from ..registry import artifacts, verified
from ...phase_3.enhanced.runtime import lock
from ...phase_4a.pilot import write_csv
from ...phase_5.curriculum import reconstruct
from ...phase_7b.experiment import read, write
from ...phase_7c.reporting import comparisons
from ...phase_7d.opening_audit import d4
from ...phase_7d.proofs import verify
from ...phase_7d.tournament import paired, results
from ...phase_7d.validation import divergence, metrics

S2, S3 = "S2/latest", "S3/latest"
BACKEND = "cuda-graph"


def plan():
    schedule = list(paired("Native", S2, S3, 2, 804120))
    schedule += list(paired("Stochastic", S2, S3, 20, 804160, (S2, S3)))
    verified("latest")
    return dict(schedule=schedule, checkpoint="latest", sha256=artifacts()["latest"][1],
                seconds=3., batch=1, backend=BACKEND, opening="7D: first six plies, top two",
                acceptance=dict(minimum_interval_for_superiority=.5, minimum_lower_interval_for_engineering=.4,
                                unknown_vcf_p95_seconds=.03, deadline_overrun_seconds=.15,
                                max_extra_regressions=0, minimum_unknown_search_work_ratio=.9,
                                minimum_additional_position_proofs=1))


def diagnostics(games):
    positions = {}
    for game in games:
        for row in game["decisions"]:
            ply = row["ply"]
            if ply not in (7, 13, 19) and row["stop"] not in ("vcf","solved"):
                continue
            moves = game["moves"][:ply]
            positions.setdefault(d4(moves), moves)
    # Deduplicate without using outcomes. Take up to 18 equal-spaced snapshots.
    samples = list(positions.values())
    for i, index in enumerate(np.linspace(0,len(samples)-1,min(18,len(samples)),dtype=int)):
        moves = samples[index]
        state = reconstruct(moves)
        for budget in (512, 3.):
            rows = []
            for variant in ("S2","S3"):
                decision, data = metrics(state,"latest",BACKEND,variant,budget,804500+i)
                proof = decision.diagnostics.get("proof")
                if proof is not None and not verify(state,proof):
                    raise ValueError("Invalid independent snapshot proof")
                rows.append(dict(case=i,variant=variant,moves=moves,budget=budget,action=int(decision.action),
                                 proof=asdict(proof) if proof else None,
                                 vcf=decision.diagnostics.get("vcf",{}),visits=decision.diagnostics["visits"],**data))
            tv = divergence(*(row["visits"] for row in rows))
            yield from (dict(row,visit_tv=tv) for row in rows)


def publish(root, destination):
    result = read(root/"selection.json")
    if result["verified_games"] != 44:
        raise ValueError("A complete, verified 44-game result is required before publishing.")
    names = ("plan.json","games_schedule.json","games/games.csv","games/decisions.csv",
             "snapshots_v2.json","matchups.csv","telemetry.csv","selection.json")
    for name in names:
        target = destination/name
        target.parent.mkdir(parents=True,exist_ok=True)
        temp = target.with_suffix(".tmp")
        copyfile(root/name,temp)
        temp.replace(target)


def audit_schedule(games, cfg):
    keys = ("cohort","black","white","seed")
    for game, assigned in zip(games,cfg["schedule"],strict=True):
        if (any(game[k]!=assigned[k] for k in keys) or game["initial_plies"]!=0
                or game["opening"]!="empty" or game["winner"] not in {-1,0,1}):
            raise ValueError("Completed game does not match the frozen schedule.")
        for row in game["decisions"]:
            if (row["budget"]!=dict(seconds=cfg["seconds"],simulations=None,nodes=None)
                    or row["deadline"]!=cfg["seconds"]):
                raise ValueError("Unexpected per-move search budget.")
            if row["stop"]=="vcf" and (row["policy"]!=S3 or row["certificate"] is None
                                      or row["simulations"]!=0 or row["fallback"]):
                raise ValueError("VCF decision lacks a certificate or declares search statistics.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--publish", type=Path)
    args = cli.parse_args()
    root = args.output
    root.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),logging.FileHandler(root/"progress.log",encoding="utf-8")])
    with lock(root/"selection.lock"), sqlite3.connect(root/"selection.sqlite3") as db:
        cfg = plan()
        frozen = root/"plan.json"
        if frozen.exists() and read(frozen)!=cfg:
            raise ValueError("Frozen closure plan changed")
        write(frozen,cfg)
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT,key TEXT,row TEXT,PRIMARY KEY(kind,key))")
        games = results(db,root,"games",cfg["schedule"],"S3",BACKEND)
        audit_schedule(games,cfg)
        verified("latest")
        findings = root/"snapshots_v2.json"
        if not findings.exists():
            write(findings,list(diagnostics(games)))
        snapshots = read(findings)
        scores = []
        telemetry = []
        for cohort in ("Native","Stochastic"):
            pool = [game for game in games if game["cohort"]==cohort]
            score, = comparisons(pool)
            scores.append(dict(score,d4_unique=len({d4(game["moves"]) for game in pool})))
            for policy in (S2,S3):
                moves = [d for game in pool for d in game["decisions"] if d["policy"]==policy]
                vcf = [d for d in moves if d["vcf_seconds"]>0]
                unknown = [d["vcf_seconds"] for d in vcf if d["stop"]!="vcf"]
                wins = sum(d["stop"]=="vcf" for d in vcf)
                telemetry.append(dict(cohort=cohort,policy=policy,moves=len(moves),vcf_attempts=len(vcf),
                                      vcf_wins=wins,vcf_rate=wins/len(vcf) if vcf else None,unknown=len(unknown),
                                      unknown_median_seconds=median(unknown) if unknown else None,
                                      unknown_p95_seconds=float(np.quantile(unknown,.95)) if unknown else 0.,
                                      unknown_max_seconds=max(unknown) if unknown else None,
                                      median_simulations=median(d["simulations"] for d in moves),
                                      median_neural_evals=median(d["neural_evals"] for d in moves),
                                      max_wall_seconds=max(d["seconds"] for d in moves),
                                      max_overrun=max(d["overrun"] for d in moves),fallback=sum(d["fallback"] for d in moves),
                                      certificates=sum(d["certificate"] is not None for d in moves),
                                      outcomes=dict(Counter(d["stop"] for d in moves))))
        write_csv(root/"matchups.csv",scores)
        write_csv(root/"telemetry.csv",telemetry)
        pairs = list(zip(snapshots[::2],snapshots[1::2],strict=True))
        additional = len({a["case"] for a,b in pairs if not a["proof"] and b["proof"]})
        regressions = len({a["case"] for a,b in pairs if a["proof"] and not b["proof"]})
        ratio = [b["inference_calls"]/a["inference_calls"] for a,b in pairs
                 if a["budget"] == 3.
                 if not a["proof"] and not b["proof"] and a["inference_calls"]]
        work_ratio = median(ratio) if ratio else None
        lo,hi = scores[1]["score_lo"],scores[1]["score_hi"]
        s3_interval = [1-float(hi),1-float(lo)] if lo is not None else None
        limit = cfg["acceptance"]
        safe = all(r["max_overrun"] <= limit["deadline_overrun_seconds"] and r["fallback"]==0
                   and r["unknown_p95_seconds"]<=limit["unknown_vcf_p95_seconds"]
                   for r in telemetry if r["policy"]==S3)
        if safe and s3_interval and s3_interval[0]>limit["minimum_interval_for_superiority"]:
            selection, basis = "S3","competitive_advantage"
        elif (safe and s3_interval and s3_interval[0]>=limit["minimum_lower_interval_for_engineering"]
              and regressions<=limit["max_extra_regressions"]
              and additional>=limit["minimum_additional_position_proofs"] and work_ratio is not None
              and work_ratio>=limit["minimum_unknown_search_work_ratio"]):
            selection,basis = "S3","engineering_choice"
        else:
            selection,basis = "S2","retain_validated_default"
        write(root/"selection.json",dict(variant=selection,basis=basis,checkpoint="latest",sha256=cfg["sha256"],
                                        backend=BACKEND, s3_score=1-float(scores[1]["paired_score"]),s3_95=s3_interval,
                                        snapshot_positions=len({row["case"] for row in snapshots}),
                                        additional_proofs=additional,proof_regressions=regressions,
                                        unknown_work_ratio=work_ratio,safety_gate=safe,
                                        verified_games=len(games),seconds=sum(game["seconds"] for game in games)))
        if args.publish is not None:
            publish(root,args.publish)


if __name__ == "__main__":
    main()
