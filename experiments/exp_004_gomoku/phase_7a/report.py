"""Verify and summarize the frozen Hybrid Architecture Pilot."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from os import sep
from pathlib import Path
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from ..phase_4a.pilot import write_csv
from ..phase_5.formal_audit import Trace
from ..phase_5.formal_report import save_plot
from ..phase_5.search_effectiveness.report import group
from .pilot import BUDGETS, CASES, RAW
from .evaluator import VARIANTS


def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def metric(rows, name, fn=median):
    values=[float(r[name]) for r in rows if r[name] not in ("",None)]
    return fn(values) if values else None


def fixed_summary(rows):
    proof=doc(CASES.with_name("proof_audit.json"))["cases"]
    for r in rows:
        name=r["case_id"]
        if name in proof and proof[name]:
            assert int(r["correct"])==int(int(r["action"]) in proof[name])
        else:
            assert r["correct"]==""
        assert int(r["visits"])==int(r["budget"]) or bool(r["root_reason"])
    for (variant,budget),data in group(rows,"variant","budget"):
        for subset,pool in (("all",data),("forced_win",[r for r in data if r["goal"]=="forced_win"]),
                            ("defense",[r for r in data if r["goal"]=="necessary_defense"]),
                            ("forced_loss",[r for r in data if r["exact"]=="-1"]),
                            ("unknown",[r for r in data if r["correct"]=="" and r["exact"]==""])):
            if not pool:
                continue
            known=[r for r in pool if r["correct"]!=""]
            hits=sum(int(r["correct"]) for r in known)
            yield dict(variant=variant,budget=int(budget),subset=subset,boards=len(pool),labeled=len(known),
                       top1=hits,accuracy=hits/len(known) if known else None,
                       correction=sum(r["correct"]=="1" and r["raw_correct"]=="0" for r in known),
                       regression=sum(r["correct"]=="0" and r["raw_correct"]=="1" for r in known),
                       missing_correct_visits=sum(not r["first_correct_visit"] for r in known) if int(budget) else None,
                       mass=metric(pool,"mass",mean),mse=metric(pool,"value_sq_error",mean),
                       **{k:metric(pool,k) for k in ("first_correct_visit","coverage","visit_entropy","mean_depth",
                                                      "max_depth","neural_evals","seconds")})


def check_games(games,decisions,starts,seeds):
    records=dict(group(decisions,"game"))
    assert len(records)==len(games)
    for g in games:
        trace=Trace()
        prefix=starts[g["opening"]]
        moves=json.loads(g["moves"])
        assert prefix==moves[:int(g["initial_plies"])] and seeds[g["opening"]]==int(g["seed"])
        assert sha256(bytes(moves)).hexdigest()==g["trajectory"]
        for a in prefix:
            trace.place(a)
        for a,r in zip(moves[len(prefix):],records[g["game"],],strict=True):
            assert trace.winner is None
            side=int(r["side"])
            assert trace.side==side and trace.ply==int(r["ply"]) and int(r["action"])==a
            assert r["policy"]==g["black" if side==1 else "white"]
            trace.place(a)
            sims=int(r["simulations"])
            if r["direct"]=="True":
                assert sims==0 and r["fallback"]=="False"
            if r["policy"]!=RAW and r["direct"]=="False" and g["lane"]!="time":
                assert sims==int(g["budget"])
            if int(r["simulations"]):
                fresh=json.loads(r["fresh"])
                weight=sum(json.loads(r["effective"]).values())
                effective=float(r["effective_inherited"])
                assert sum(fresh.values())==sims and all(isinstance(v,int) for v in fresh.values())
                assert abs(weight-effective-sims)<1e-7
                if g["mode"]=="R2" and g["lane"]!="time":
                    assert float(r["historical_fraction"])<=.2+1e-10
        assert trace.winner==int(g["winner"])
        assert trace.winner*(-1 if g["swapped"]=="True" else 1)==int(g["subject_reward"])


def wdl(games):
    for view,by in (("all",()),("opening",("opening",)),("color",("swapped",))):
        for key,pool in group(games,"subject","opponent","lane","budget","mode",*by):
            count=Counter(int(r["subject_reward"]) for r in pool)
            clusters=len({(r["opening"],r["seed"]) for r in pool})
            yield dict(subject=key[0],opponent=key[1],lane=key[2],budget=key[3],mode=key[4],
                       view=view,stratum=key[5] if by else "",games=len(pool),clusters=clusters,
                       unique=len({r["trajectory"] for r in pool}),wins=count[1],draws=count[0],losses=count[-1])


def costs(games,decisions,by_opening=False):
    index={r["game"]:r for r in games}
    rows=[dict(**r,subject=index[r["game"]]["subject"],opponent=index[r["game"]]["opponent"],
               opening=index[r["game"]]["opening"]) for r in decisions]
    fields=("subject","opponent","lane","budget","mode","policy")+(("opening",) if by_opening else ())
    for key,pool in group(rows,*fields):
        active=[r for r in pool if r["direct"]=="False"]
        hit=[r for r in active if r["hit"]=="True"]
        def outside_fresh_max(r):
            fresh=json.loads(r["fresh"])
            return bool(int(r["simulations"]) and fresh[r["action"]]<max(fresh.values()))
        yield dict(zip(fields,key),
                   moves=len(pool),searched=len(active),direct=len(pool)-len(active),hits=len(hit),
                   fallback=sum(r["fallback"]=="True" for r in pool),
                   warm_mass_conflicts=sum(r["history_conflict"]=="True" for r in hit),
                   final_vs_fresh=sum(r["fresh_action"] and r["action"]!=r["fresh_action"] for r in hit),
                   final_outside_fresh_max=sum(outside_fresh_max(r) for r in hit),
                   mean_time_all=metric(pool,"seconds",mean),median_time_all=metric(pool,"seconds"),
                   median_time_search=metric(active,"seconds"),
                   max_overrun_ms=1000*(metric(pool,"overrun",max) or 0.),median_sims=metric(active,"simulations"),
                   median_neural_evals=metric(active,"neural_evals"),median_cached_visits=metric(hit,"inherited"),
                   median_discounted_visits=metric(hit,"effective_inherited"),
                   max_history_fraction=metric(active,"historical_fraction",max),
                   peak_tree_nodes=metric(active,"nodes",max),peak_tree_array_bytes=metric(active,"tree_array_bytes",max),
                   cache_hits=metric(active,"cache_hits",sum),median_depth=metric(active,"depth"),
                   reroot_seconds=metric(pool,"advance_seconds",sum),discount_seconds=metric(pool,"discount_seconds",sum))


def figures(fixed, through, dest):
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    raw=next(r["accuracy"] for r in fixed if r["variant"]==RAW and r["subset"]=="all")
    axes[0].axhline(raw,ls="--",color=".3",label=RAW)
    for variant in VARIANTS:
        data=sorted((r for r in fixed if r["variant"]==variant and r["subset"]=="all"),key=lambda r:r["budget"])
        for ax,key in zip(axes,("accuracy","mse"),strict=True):
            ax.plot([r["budget"] for r in data],[r[key] for r in data],marker="o",label=variant)
    axes[0].set(title="Certified action accuracy",ylabel="Hit rate")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(title="Root Value error on ±1 boards",ylabel="MSE",yscale="log")
    for ax in axes:
        ax.set(xscale="log",xlabel="Simulations")
        ax.tick_params(axis="x",which="minor",labelbottom=False)
        ax.set_xticks(BUDGETS,[str(x) for x in BUDGETS])
    axes[0].legend(fontsize=8)
    save_plot(fig,dest,"fixed.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for (mode,batch),rs in group(through,"mode","batch"):
        rows=sorted(rs,key=lambda r:int(r["budget"]))
        for ax,key,title in zip(axes,("games_hour","positions_s"),("Complete games / hour","Positions / second"),strict=True):
            ax.plot([int(r["budget"]) for r in rows],[float(r[key]) for r in rows],marker="o",label=f"{mode}, batch {batch}")
            ax.set(title=title,xlabel="Simulations")
            ax.set_xticks((512,1024))
    axes[0].legend()
    save_plot(fig,dest,"throughput.png")


def run(work,dest):
    dest.mkdir(parents=True,exist_ok=True)
    setup=doc(work/"match_config.json")
    games,decisions,plays,plays_d=[read(work/f"{n}.csv") for n in ("games","games_decisions","selfplay","selfplay_decisions")]
    if setup.get("supplement"):
        offset=len(games)
        for history,tail in ((games,"supplement.csv"),(decisions,"supplement_decisions.csv")):
            history.extend(dict(r,game=str(int(r["game"])+offset)) for r in read(work/tail))
    check_games(games,decisions,setup["starts"],setup["seeds"])
    check_games(plays,plays_d,setup["throughput_starts"],setup["throughput_seeds"])
    live=Counter((r["lane"],float(r["budget"]),r["mode"],r["subject"],r["opponent"],r["opening"],int(r["seed"]),
                  r["swapped"]=="True") for r in games)
    planned=Counter(tuple(r) for block in setup["strength"]+setup["reuse_schedule"]+setup.get("supplement",[]) for r in block)
    assert live==planned
    fixed=read(work/"fixed.csv")
    temperatures=read(work/"temperature.csv")
    assert len(fixed)==41*(1+len(VARIANTS)*len(BUDGETS))
    assert len(temperatures)==2*3*2*8
    selected=list(fixed_summary(fixed))
    temp_summary=list(fixed_summary(temperatures))
    through=read(work/"throughput.csv")
    play_moves=dict(group(plays_d,"game"))
    play_cost=[]
    for g in plays:
        plies=play_moves[g["game"],]
        play_cost.append(dict(game=g["game"],cell=g["stage"],opening=g["opening"],seed=g["seed"],
            seconds=g["seconds"],positions=len(plies),direct=sum(r["direct"]=="True" for r in plies),
            simulations=sum(int(r["simulations"]) for r in plies),neural_evals=sum(int(r["neural_evals"]) for r in plies),
            reuse_hits=sum(r["hit"]=="True" for r in plies),max_tree_array_bytes=metric(plies,"tree_array_bytes",max)))
    estimates=[]
    for r in through:
        for hours in (4,8):
            estimates.append(dict(mode=r["mode"],budget=r["budget"],batch=r["batch"],hours=hours,
                                  games=float(r["games_hour"])*hours,positions=float(r["positions_s"])*3600*hours))
    forced=doc(work/"forced_probe.json")
    assert forced["forced_simulations"]==0 and forced["opponent_node_simulations"]==128
    assert forced["hit"] and not forced["unexplored_hit"]
    for r in read(work/"reuse_prefix.csv"):
        if r["mode"]=="R2":
            assert float(r["historical_fraction"])<=.2+1e-10
    for k,rows in (("fixed_summary",selected),("temperature_summary",temp_summary),("wdl",list(wdl(games))),
                   ("match_cost",list(costs(games,decisions))),
                   ("match_cost_by_opening",list(costs(games,decisions,by_opening=True))),
                   ("selfplay_game_costs",play_cost),("throughput_estimates",estimates)):
        write_csv(dest/f"{k}.csv",rows)
    for basename,rows in (("games",games),("games_decisions",decisions)):
        write_csv(dest/f"{basename}.csv",rows)
    for name in ("config.json","fixed_run.json","match_config.json","fixed.csv","temperature.csv","reuse_prefix.csv",
                 "forced_probe.json","selfplay.csv","selfplay_decisions.csv","throughput.csv"):
        shutil.copyfile(work/name,dest/name)
    for name in ("fixed_exit.json","full_exit.json","temperature_exit.json","supplement_exit.json"):
        if (work/name).exists():
            shutil.copyfile(work/name,dest/name)
    for name in ("fixed.log","full.log","temperature.log","supplement.log","regression.log"):
        if (work/name).exists():
            text=(work/name).read_text(encoding="utf-8-sig").replace(str(Path.cwd())+sep,"")
            (dest/name).write_text(text,encoding="utf-8")
    hashes={}
    for name in ("cases.json","proof_audit.json"):
        with CASES.with_name(name).open("rb") as stream:
            hashes[name]=file_digest(stream,"sha256").hexdigest()
    report=dict(games=len(games),unique_games=len({r["trajectory"] for r in games}),decisions=len(decisions),
                selfplay_games=len(plays),unique_selfplay=len({r["trajectory"] for r in plays}),selfplay_decisions=len(plays_d),
                proof_sha256=hashes)
    (dest/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    figures(selected,through,dest)
    print(report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.work,args.output)


if __name__=="__main__":
    main()
