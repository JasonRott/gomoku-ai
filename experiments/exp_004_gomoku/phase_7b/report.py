"""Learning curves, cluster-aware WDL and compatible-cohort Elo."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from os import sep
from pathlib import Path
import platform
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import scipy
import torch

from ..phase_4a.pilot import write_csv
from ..phase_5.formal_report import save_plot
from ..phase_5.search_effectiveness.report import group
from ..phase_6.comparative_report import elos
from .experiment import FORMAL, read, write


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def metric(rows,key,fn=median):
    vals=[float(r[key]) for r in rows if r[key] not in ("",None)]
    return fn(vals) if vals else None


def learning():
    with (FORMAL/"training.jsonl").open(encoding="utf-8") as stream:
        records=[json.loads(row) for row in stream]
    count=0
    for r in records:
        count+=r["simulations"]
        elapsed=r["active_seconds"]
        yield dict(round=r["rounds"],stage=r["stage"],active_hours=elapsed/3600,games=r["games"],
                   transitions=r["transitions"],updates=r["updates"],version=r["version"],
                   td_loss=r["td_loss"],policy_loss=r["policy_loss"],gradient_norm=r["gradient_norm"],
                   q_min=r["q_min"],q_max=r["q_max"],policy_evidence=r["policy_evidence_fraction"],
                   policy_samples=r["policy_batch_fraction"],evidence_sources=r["policy_sources"],
                   black_rate=r["outcomes"].get("1",0)/20,white_rate=r["outcomes"].get("-1",0)/20,
                   draw_rate=r["outcomes"].get("0",0)/20,opponents=r["opponents"],families=r["families"],
                   unique_game_ratio=r["unique_game_ratio"],canonical_state_ratio=r["canonical_state_ratio"],
                   games_hour=r["games"]*3600/elapsed,positions_hour=r["transitions"]*3600/elapsed,
                   updates_hour=r["updates"]*3600/elapsed,round_simulations=r["simulations"],
                   cumulative_simulations=count,selfplay_s=r["selfplay_seconds"],cpu_s=r["selfplay_cpu_seconds"],
                   gpu_s=r["selfplay_gpu_seconds"],transfer_s=r["inference_transfer_seconds"],
                   optimizer_s=r["optimizer_seconds"],peak_gpu_mb=r["gpu_peak_bytes"]/1024**2)


def category(r):
    return f'{r["horizon"]}-ply' if r["goal"]=="forced_win" else r["goal"]


def summarize_fixed(rows):
    for (checkpoint,mode,budget),data in group(rows,"checkpoint","mode","budget"):
        for scope,subset in (("all",data),*((key[0],pool) for key,pool in group(data,"suite")),
                             *((name,[r for r in data if category(r)==name]) for name in sorted({category(r) for r in data}))):
            known=[r for r in subset if r["correct"]!=""]
            wins=sum(int(r["correct"]) for r in known)
            action_errors=[]
            search_errors=[]
            for r in subset:
                if r["proof_value"]!="1":
                    continue
                action_errors.extend((q-1.)**2 for q in json.loads(r["target_q"]).values())
                visits=json.loads(r["target_visits"])
                search_errors.extend((q-1.)**2 for a,q in json.loads(r["target_q_search"]).items()
                                     if q is not None and visits[a])
            yield dict(checkpoint=checkpoint,mode=mode,budget=budget,scope=scope,n=len(subset),known=len(known),
                       correct=wins,accuracy=wins/len(known) if known else None,
                       correction=sum(r["correct"]=="1" and r["raw_correct"]=="0" for r in known),
                       regression=sum(r["correct"]=="0" and r["raw_correct"]=="1" for r in known),
                       mass=metric(known,"correct_mass",mean),root_mse=metric(subset,"root_mse",mean),
                       raw_q_mse=metric(subset,"raw_q_mse",mean),
                       certified_action_q_mse=mean(action_errors) if action_errors else None,
                       searched_certified_action_q_mse=mean(search_errors) if search_errors else None,
                       coverage=metric(subset,"coverage"),
                       first_correct=metric(known,"first_correct"),depth=metric(subset,"max_depth"),
                       simulations=metric(subset,"simulations"),seconds=metric(subset,"seconds"),
                       evaluations=metric(subset,"neural_evals"))


def strata(g):
    if g["cohort"]=="screen":
        return "screen/512"
    if g["limit"]:
        return f'time/{float(g["limit"]):g}/{g["mode"]}'
    return f'sim/{g["cap"]}/{g["mode"]}'


def cluster_scores(games, *, wins_only=False):
    """Merge opening/seed groups if they share an identical complete trajectory."""
    by=defaultdict(list)
    owner={}
    parent={}

    def find(k):
        while parent[k]!=k:
            k=parent[k]
        return k

    for g in games:
        k=(g["opening"],g["seed"])
        parent.setdefault(k,k)
        previous=owner.setdefault(g["trajectory"],k)
        parent[find(k)]=find(previous)
        score=int(g["score"])
        by[k].append(float(score==1) if wins_only else (1+score)/2)
    merged=defaultdict(list)
    for k,values in by.items():
        merged[find(k)].extend(values)
    return [mean(values) for values in merged.values()]


def interval(scores):
    if len(scores)<2:
        return None,None
    rng=np.random.default_rng(725910)
    values=rng.choice(scores,(10000,len(scores))).mean(axis=1)
    return tuple(map(float,np.quantile(values,(.025,.975))))


def directional(games):
    for g in games:
        batch=strata(g)
        yield dict(g,batch=batch,subject_color="white" if g["swap"]=="True" else "black")
        if g["subject"]!=g["opponent"]:
            yield dict(g,batch=batch,subject=g["opponent"],opponent=g["subject"],score=-int(g["score"]),
                       subject_color="black" if g["swap"]=="True" else "white")


def wdl(games):
    expanded=list(directional(games))
    for stratum in ("all","opening","family","subject_color"):
        extra=() if stratum=="all" else (stratum,)
        for ks,rows in group(expanded,"batch","subject","opponent",*extra):
            c=Counter(int(g["score"]) for g in rows)
            scores=cluster_scores(rows)
            lo,hi=interval(scores)
            win_lo,win_hi=interval(cluster_scores(rows,wins_only=True))
            uniq=len({r["trajectory"] for r in rows})
            yield dict(cohort=ks[0],subject=ks[1],opponent=ks[2],view=stratum,level=ks[3] if extra else "",
                       n=len(rows),unique=uniq,duplicates=len(rows)-uniq,clusters=len(scores),W=c[1],D=c[0],L=c[-1],
                       win_rate=c[1]/len(rows),win_lo=win_lo,win_hi=win_hi,
                       score=(c[1]+.5*c[0])/len(rows),cluster_lo=lo,cluster_hi=hi)


def paired(games,planning):
    rows=[g for g in directional(games) if g["subject"]==planning and not g["batch"].startswith("screen")]
    comparisons=(("sim/512/R0","sim/2048/R0"),("sim/512/R0","sim/512/R2"),("time/1/R0","time/1/R2"))
    for (opponent,),pool in group(rows,"opponent"):
        for before,after in comparisons:
            sides={}
            for batch in (before,after):
                sides[batch]={(g["opening"],g["seed"],g["subject_color"]):g for g in pool if g["batch"]==batch}
            first,second=(sides[b] for b in (before,after))
            common=sorted(first.keys() & second.keys())
            if not common:
                continue
            pairs=[dict(opening=k[0],seed=k[1],score=(int(second[k]["score"])-int(first[k]["score"]))/2,
                        before=first[k]["trajectory"],after=second[k]["trajectory"]) for k in common]
            # Repeated trajectories in either arm must keep their resampling units linked.
            clusters=defaultdict(set)
            for p in pairs:
                k=(p["opening"],p["seed"])
                clusters[p["before"]].add(k)
                clusters[p["after"]].add(k)
            connected={k:{k} for k in sorted({(p["opening"],p["seed"]) for p in pairs})}
            for links in clusters.values():
                union=set().union(*(connected[k] for k in links))
                for k in union:
                    connected[k]=union
            pools=defaultdict(list)
            for p in pairs:
                k=(p["opening"],p["seed"])
                pools[min(connected[k])].append(p["score"])
            scores=[mean(values) for values in pools.values()]
            lo,hi=interval(scores)
            yield dict(subject=planning,opponent=opponent,reference=before,alternative=after,n_per_arm=len(pairs),
                       clusters=len(scores),delta=mean(scores),lo=lo,hi=hi)


def timings(games,decisions):
    lookup={(g["cohort"],g["game"]):g for g in games}
    rows=[]
    for d in decisions:
        g=lookup[d["cohort"],d["game"]]
        rows.append(dict(d,batch=strata(g),family=g["family"],opponent=g["white"] if d["side"]=="1" else g["black"]))
    for key,pool in group(rows,"batch","policy","opponent"):
        active=[r for r in pool if r["direct"]=="False"]
        hits=[r for r in active if r["hit"]=="True"]
        yield dict(cohort=key[0],policy=key[1],opponent=key[2],moves=len(pool),ordinary=len(active),
                   direct=len(pool)-len(active),hits=len(hits),hit_rate=len(hits)/len(active) if active else None,
                   fallback=sum(r["fallback"]=="True" for r in pool),mean_seconds=metric(pool,"seconds",mean),
                   median_seconds=metric(pool,"seconds"),active_seconds=metric(active,"seconds"),
                   max_overrun_ms=1000*(metric(pool,"overrun",max) or 0),median_simulations=metric(active,"simulations"),
                   median_nodes=metric(active,"nodes"),depth=metric(active,"depth"),
                   neural_evals=metric(active,"neural_evals"),median_cache_hits=metric(hits,"cache_hits"),
                   median_reuse_maintenance_ms=1000*metric(hits,"maintenance_seconds") if hits else None,
                   max_tree_nodes=metric(active,"tree_nodes",max),
                   max_tree_array_bytes=metric(active,"tree_array_bytes",max),history_max=metric(hits,"old_fraction",max),
                   prior_conflicts=sum(r["history_conflict"]=="True" for r in hits))


def confirmation(games,selection,points):
    metadata={p["name"]:p for p in points}
    for mode in ("raw","p0"):
        pools={}
        for point in selection["cohort"]:
            found=[g for g in games if g["cohort"]=="holdout" and g["subject"]==f"{mode}:{point}"
                   and g["opponent"]==f"{mode}:initial"]
            pools[point]=found
        common=set.intersection(*({g["opening"] for g in rows} for rows in pools.values()))
        for point,rows in pools.items():
            shared=[g for g in rows if g["opening"] in common]
            assert len(shared)==2*len(common)
            score=cluster_scores(shared)
            c=Counter(int(g["score"]) for g in shared)
            lo,hi=interval(score)
            yield dict(mode=mode,checkpoint=point,sha256=metadata[point]["sha256"],n=len(shared),
                       openings=len(common),clusters=len(score),W=c[1],D=c[0],L=c[-1],
                       score=(c[1]+.5*c[0])/len(shared),lo=lo,hi=hi,
                       nominated=point==selection["raw" if mode=="raw" else "planning"])


def figures(dest,curve,fixed,scales,checks,outcomes,costs,selection):
    hours=[r["active_hours"] for r in curve]
    fig,axes=plt.subplots(3,3,figsize=(12,8.6),layout="constrained")
    panels=[("Optimization loss",("td_loss","policy_loss")),("Gradient norm",("gradient_norm",)),
            ("DDQN Q range",("q_min","q_max")),("Data and updates",("transitions","updates")),
            ("Policy evidence",("policy_evidence","policy_samples")),("Diversity",("unique_game_ratio","canonical_state_ratio")),
            ("Black / white outcomes",("black_rate","white_rate")),("CPU / GPU round costs",("cpu_s","gpu_s","transfer_s","optimizer_s")),
            ("Generation rate",("positions_hour","updates_hour"))]
    for ax,(title,fields) in zip(axes.flat,panels,strict=True):
        for field in fields:
            ax.plot(hours,[r[field] for r in curve],label=field.replace("_"," "),lw=1)
        ax.set(title=title,xlabel="Active hours")
        if "td_loss" in fields:
            ax.set_yscale("log")
        ax.axvline(4,color=".6",lw=.7,ls=":")
        ax.legend(fontsize=7)
    save_plot(fig,dest,"learning_curves.png")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout="constrained")
    for ax,column,title in zip(axes,("families","opponents"),("Opening families","Actual opponent mix"),strict=True):
        windows=[]
        for start in range(0,len(curve),10):
            pool=curve[start:start+10]
            aggregate=Counter()
            for r in pool:
                aggregate.update({k:v for k,v in r[column].items() if not k.startswith("transition_")})
                aggregate["historical"]+=sum(v for k,v in r[column].items() if k.startswith("transition_"))
            windows.append((pool[-1]["active_hours"],aggregate))
        keys=sorted(set().union(*(v.keys() for _,v in windows)))
        keys=[k for k in keys if any(v[k] for _,v in windows)]
        ax.stackplot([x for x,_ in windows],*[[v[k]/sum(v.values()) for _,v in windows] for k in keys],
                     labels=keys)
        ax.set(title=title,xlabel="Active hours",ylim=(0,1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=7,loc="upper center")
    save_plot(fig,dest,"training_mix.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    point_x={r["name"]:r["active_seconds"]/3600 for r in checks}
    for mode in ("raw","tactical","p0"):
        data=[r for r in fixed if r["scope"]=="new" and r["mode"]==mode]
        ordered=sorted(data,key=lambda r:point_x[r["checkpoint"]])
        axes[0].plot([point_x[r["checkpoint"]] for r in ordered],[r["accuracy"] for r in ordered],
                     label=mode,marker="o",ms=3)
    for mode in ("raw","p0"):
        pool=[r for r in outcomes if r["cohort"]=="screen/512" and r["opponent"]==f"{mode}:initial"
              and r["subject"].startswith(f"{mode}:") and r["view"]=="all"]
        pool.sort(key=lambda r:point_x[r["subject"].split(":")[1]])
        axes[1].plot([point_x[r["subject"].split(":")[1]] for r in pool],[r["score"] for r in pool],
                     label=mode,marker="o",ms=3)
    for ax,title in zip(axes,("New certified boards","Paired screening (4 games per point)"),strict=True):
        ax.set(title=title,xlabel="Checkpoint active hours",ylim=(-.03,1.03))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend()
    save_plot(fig,dest,"checkpoint_screening.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for scope in ("all","legacy","new"):
        data=sorted((r for r in scales if r["mode"]=="p0" and r["scope"]==scope),key=lambda r:int(r["budget"]))
        axes[0].plot([int(r["budget"]) for r in data],[r["accuracy"] for r in data],marker="o",label=scope)
    axes[0].set(title="Fixed action hit rate",xlabel="Simulations",xscale="log",ylim=(-.03,1.03))
    axes[0].set_xticks((128,512,1024,2048,4096),("128","512","1024","2048","4096"))
    axes[0].tick_params(axis="x",which="minor",labelbottom=False)
    subject=f'p0:{selection["planning"]}'
    index={(r["cohort"],r["policy"],r["opponent"]):r for r in costs}
    timed=[r for r in outcomes if r["cohort"].startswith("time/") and r["cohort"].endswith("/R0") and
           r["subject"]==subject and r["view"]=="all"]
    for (opponent,),data in group(timed,"opponent"):
        x=sorted(((index[r["cohort"],subject,opponent]["median_seconds"],r["win_rate"]) for r in data))
        axes[1].plot([p[0] for p in x],[p[1] for p in x],marker="o",label=opponent)
    axes[1].set(title="Equal-time win rate (2–4 games per point)",xlabel="Median decision seconds",xscale="log",ylim=(-.03,1.03))
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=8)
    save_plot(fig,dest,"search_and_latency.png")


def run(work,dest):
    dest.mkdir(parents=True,exist_ok=True)
    cfg=read(work/"setup.json")
    selection=read(work/"selection.json")
    curve=list(learning())
    raw_fixed=csv_rows(work/"fixed.csv")
    assert len(curve)==321
    assert len(raw_fixed)==len({p["alias"] for p in cfg["checkpoints"]})*len(cfg["cases"])*3
    fixed=list(summarize_fixed(raw_fixed))
    scales=list(summarize_fixed(csv_rows(work/"scaling.csv")))
    raw_pv=csv_rows(work/"scaling.csv")
    pv_names={r["case_id"] for r in raw_pv if r["mode"]=="pv"}
    matched=list(summarize_fixed([r for r in raw_pv if r["case_id"] in pv_names and r["budget"] in ("512","1024")]))
    games,decisions=[],[]
    for name in ("screen","holdout","budget"):
        games.extend(csv_rows(work/f"{name}_games.csv"))
        decisions.extend(csv_rows(work/f"{name}_decisions.csv"))
    outcomes=list(wdl(games))
    costs=list(timings(games,decisions))
    distinct={}
    for g in games:
        cohort=strata(g)
        if cohort.startswith("screen") or g["black"]==g["white"]:
            continue
        distinct.setdefault((cohort,g["black"],g["white"],g["trajectory"]),
                            dict(g,cohort=cohort,winner=int(g["winner"])))
    comparisons=list(paired(games,f'p0:{selection["planning"]}'))
    artifacts=dict(learning_curves=curve,fixed_summary=fixed,scaling_summary=scales,pv_matched=matched,
                   games=games,decisions=decisions,wdl=outcomes,latency=costs,paired_deltas=comparisons,
                   relative_elo=list(elos(list(distinct.values()))),
                   checkpoint_confirmation=list(confirmation(games,selection,cfg["checkpoints"])))
    native=csv_rows(work/"native_latency.csv")
    artifacts["native_latency_summary"]=[dict(checkpoint=k[0],mode=k[1],positions=len(rows),
        median_seconds=metric(rows,"seconds"),mean_seconds=metric(rows,"seconds",mean))
        for k,rows in group(native,"checkpoint","mode")]
    for name,rows in artifacts.items():
        write_csv(dest/f"{name}.csv",rows)
    files=("setup.json","selection.json","fixed.csv","scaling.csv","screen_plan.json","holdout_plan.json","budget_plan.json",
           "fixed_exit.json","full_exit.json","run_time.json","reuse_prefix.csv","forced_probe.json","native_latency.csv")
    for name in files:
        shutil.copyfile(work/name,dest/name)
    for name in ("fixed.log","full.log","regression.log"):
        if (work/name).exists():
            (dest/name).write_text((work/name).read_text(encoding="utf-8-sig").replace(str(Path.cwd())+sep,""),
                                   encoding="utf-8")
    verification=dict(games=len(games),distinct_games=len({g["trajectory"] for g in games}),decisions=len(decisions),
                      fixed=len(raw_fixed),scaling=len(raw_pv),cohorts={k[0]:len(rows) for k,rows in group(games,"cohort")})
    write(dest/"verification.json",verification)
    write(dest/"runtime.json",dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,
                                  matplotlib=matplotlib.__version__,torch=str(torch.__version__),cuda=torch.version.cuda,
                                  scipy=scipy.__version__,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None))
    figures(dest,curve,fixed,scales,cfg["checkpoints"],outcomes,costs,selection)
    print(verification)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    run(args.work,args.output)


if __name__=="__main__":
    main()
