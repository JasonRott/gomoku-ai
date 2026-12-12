"""Summarize archived labels, paired replay searches, and terminal counterfactuals."""
import argparse
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from ...phase_4a.pilot import write_csv
from ..curriculum import canonical, reconstruct
from ..formal_audit import Trace
from ..formal_report import save_plot
from ..search_effectiveness.report import group
from .audit import BUDGETS


def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def summary(rows):
    raw={r["id"]:r for r in rows if r["method"]=="raw"}
    archive={r["id"]:r for r in rows if r["method"]=="archive"}
    replicated={r["id"]:r for r in rows if r["method"]=="reconstructed" and r["budget"]=="128"}
    for stage in ("all","A","B","C"):
        eligible=[r for r in rows if stage=="all" or r["stage"]==stage]
        for (method,budget),pool in group(eligible,"method","budget"):
            positive=[r for r in pool if r["exact"]=="1"]
            exact=[r for r in pool if r["exact"]]
            unknown=[r for r in pool if not r["exact"]]
            evaluation=[(float(r["root_value"] or r["prediction"]),float(r["exact"])) for r in exact
                        if method!="archive"]
            comparisons=[]
            for name, reference in (("raw",raw),("archive",archive)):
                pairs=[(r["top1_correct"]=="True",reference[r["id"]]["top1_correct"]=="True") for r in positive]
                comparisons.extend(((f"correction_vs_{name}",sum(a and not b for a,b in pairs)),
                                    (f"regression_vs_{name}",sum(b and not a for a,b in pairs))))
            yield dict(stage=stage,method=method,budget=int(budget),positions=len(pool),proved_wins=len(positive),
                       proved_losses=len(exact)-len(positive),unknown=len(unknown),
                       hit=sum(r["top1_correct"]=="True" for r in positive),
                       mean_correct_mass=mean(float(r["mass"]) for r in positive),
                       median_correct_rank=median(int(r["rank"]) for r in positive),**dict(comparisons),
                       mean_entropy=mean(float(r["entropy"]) for r in pool),
                       mean_tv_archive=mean(float(r["historical_tv"]) for r in pool),
                       mean_tv_archive_unknown=mean(float(r["historical_tv"]) for r in unknown),
                       top1_changed_vs_archive=sum(r["top1"]!=archive[r["id"]]["top1"] for r in pool),
                       all_value_mse=mean((v-t)**2 for v,t in evaluation) if evaluation else None,
                       positive_value_bias=mean(v-t for v,t in evaluation if t==1) if evaluation else None,
                       negative_value_bias=mean(v-t for v,t in evaluation if t==-1) if any(t==-1 for _,t in evaluation) else None,
                       terminal_conflicts=sum(r["exact"]!=r["value_target"] for r in exact),
                       wrong_policy_and_conflict=sum(r["top1_correct"]=="False" and r["exact"]!=r["value_target"]
                                                     for r in positive),
                       median_seconds=median(float(r["seconds"]) for r in pool) if method!="archive" else None,
                       median_neural_evals=median(int(r["neural_evals"]) for r in pool) if method=="reconstructed" else None,
                       mean_tv_reconstruction_at_128=mean(float(replicated[r["id"]]["historical_tv"]) for r in pool))


def verify(rows, games, controls):
    by_id={r["id"]:r for r in rows if r["method"]=="archive"}
    identities=set()
    for (identifier,),family in group(rows,"id"):
        assert len(family)==6 and identifier in by_id
        assert {int(r["budget"]) for r in family if r["method"]=="reconstructed"}==set(BUDGETS)
        state=Trace()
        moves=json.loads(family[0]["moves"])
        for a in moves:
            state.place(a)
        assert state.winner is None and (state.side==int(family[0]["side"]))
        identities.add(canonical(reconstruct(moves)))
        for r in family:
            distribution=np.asarray(json.loads(r["distribution"]))
            assert np.isclose(distribution.sum(),1) and np.all(distribution>=0)
            assert np.all(distribution[np.asarray(state.cells)!=0]==0)
            assert r["value_source"]=="terminal"
    assert len(identities)==len(by_id)
    for r in games:
        trace=Trace()
        moves=json.loads(r["moves"])
        original=by_id[r["id"]]
        assert original["exact"]=="1" and moves[:int(r["initial_ply"])]==json.loads(original["moves"])
        for a in moves:
            trace.place(a)
        assert trace.winner==int(r["winner"]) and trace.winner*int(r["side"])==int(r["terminal_outcome"])
    for r in controls:
        assert r["value_source"]=="exact" and r["value_target"]==r["exact"]


def run(work, dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows,games,controls=(read(work/f"{x}.csv") for x in ("fixed","continuations","exact_controls"))
    verify(rows,games,controls)
    published=Path(__file__).resolve().parents[1]/"results/enhanced/selfplay_games.jsonl.gz"
    config=json.loads((work/"config.json").read_text(encoding="utf-8"))
    with gzip.open(published,"rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==config["archive_sha256"]
    results=list(summary(rows))
    write_csv(dest/"summary.csv",results)
    for n in ("fixed.csv","continuations.csv","exact_controls.csv","config.json","exit.json"):
        shutil.copyfile(work/n,dest/n)
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for stage in ("all","A","B","C"):
        data=sorted((r for r in results if r["stage"]==stage and r["method"]=="reconstructed"),key=lambda r:r["budget"])
        for ax,key,label in zip(axes,("mean_correct_mass","all_value_mse","median_seconds"),
                                ("Proved winning move mass","Root Value MSE against proof","Median search seconds"),strict=True):
            ax.plot([r["budget"] for r in data],[r[key] for r in data],marker="o",label=stage)
            ax.set(xscale="log",title=label,xlabel="Simulations")
            ax.set_xticks(BUDGETS,[str(n) for n in BUDGETS])
            ax.tick_params(axis="x",which="minor",labelbottom=False)
    axes[0].legend(fontsize=8)
    save_plot(fig,dest,"audit.png")
    print(f"Verified {len(rows)} label and search comparisons, {len(controls)} exact controls and {len(games)} counterfactual games")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.work,args.output)


if __name__=="__main__":
    main()
