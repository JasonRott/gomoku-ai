"""Audit and summarize the frozen-search research archive."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from ...phase_4a.pilot import write_csv
from ..curriculum import canonical, reconstruct
from ..formal_audit import Trace
from ..formal_report import save_plot
from .solver import actions, from_moves, win_points


def read(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def group(rows, *keys):
    result=defaultdict(list)
    for r in rows:
        result[tuple(r[k] for k in keys)].append(r)
    return result.items()


def metric(rows, name, aggregate=median):
    data=[float(r[name]) for r in rows if r[name]!=""]
    return aggregate(data) if data else None


def check_cases(config):
    known=set()
    for name,case in config["cases"].items():
        state=reconstruct(case["moves"])
        trace=Trace()
        for a in case["moves"]:
            trace.place(a)
        black,white=from_moves(case["moves"])
        assert set(actions(win_points(black,white)))==set(trace.targets[1])
        assert set(actions(win_points(white,black)))==set(trace.targets[-1])
        assert trace.side==case["color"]
        key=canonical(state)
        if case["suite"]=="new":
            assert key not in known and not trace.targets[1] and not trace.targets[-1], name
        known.add(key)


def check_games(config, games, decisions):
    by_game=dict(group(decisions,"game"))
    expected=Counter(tuple(spec) for stage in ("sim_screen","sim_followup","time_screen","time_followup")
                     for suite in config[stage] for spec in suite)
    actual=Counter()
    for row in games:
        trace=Trace()
        moves=json.loads(row["moves"])
        prefix=config["starts"][row["opening"]]
        assert moves[:int(row["initial_plies"])]==prefix
        for action in prefix:
            trace.place(action)
        logs=by_game[row["game"],]
        assert len(logs)==len(moves)-len(prefix)
        for action, rec in zip(moves[len(prefix):],logs,strict=True):
            policy=row["black"] if trace.side==1 else row["white"]
            opportunity,hit=trace.tactical(action)
            assert (trace.ply,trace.side,policy,action,opportunity,str(hit))==(
                int(rec["ply"]),int(rec["side"]),rec["policy"],int(rec["action"]),rec["opportunity"],rec["hit"])
            simulations=int(rec["simulations"])
            if rec["exact"]=="True":
                assert simulations==0 and rec["fallback"]=="False"
            if row["lane"]=="time" and rec["limit"]:
                assert float(rec["limit"])==float(row["budget"])
                assert abs(float(rec["overrun"])-max(0.,float(rec["seconds"])-float(rec["limit"])))<1e-8
            if row["lane"]=="sim" and rec["search_budget"] and rec["exact"]=="False":
                assert simulations==int(rec["search_budget"])==int(row["budget"])
            if rec["node_budget"]:
                assert int(rec["nodes"])<=int(rec["node_budget"])
            trace.place(action)
        assert trace.winner==int(row["winner"])
        swapped=row["white"]==row["subject"]
        assert int(row["subject_reward"])==trace.winner*(-1 if swapped else 1)
        actual[(f'{row["lane"]}/{row["budget"]}',row["checkpoint"],row["opponent"],row["opening"],int(row["seed"]),
                swapped,row["subject"].split(":")[0])]+=1
    assert actual==expected and len(by_game)==len(games)


def fixed_summary(rows):
    for keys,values in group(rows,"checkpoint","mode","budget","suite"):
        for subset in ("all_labeled","immediate","forced_win","necessary_defense"):
            pool=[r for r in values if r["correct"]!="" and (subset=="all_labeled"
                  or subset=="immediate" and r["goal"].startswith("immediate") or r["goal"]==subset)]
            if not pool:
                continue
            n=len(pool)
            searched=[r for r in pool if not r["root_reason"]]
            hits=sum(int(r["correct"]) for r in pool)
            raw=sum(int(r["raw_correct"]) for r in pool)
            corrected=sum(r["correct"]=="1" and r["raw_correct"]=="0" for r in pool)
            regress=sum(r["correct"]=="0" and r["raw_correct"]=="1" for r in pool)
            visited=[r for r in pool if r["first_correct_visit"]]
            yield dict(checkpoint=keys[0],mode=keys[1],budget=int(keys[2]),suite=keys[3],subset=subset,n=n,
                       hit=hits,accuracy=hits/n,raw=raw,correction=corrected,regression=regress,
                       direct=n-len(searched),differs=sum(int(r["differs"]) for r in pool),
                       any_correct_visited=len(visited),median_first_visit=metric(visited,"first_correct_visit"),
                       radius_missed=sum(bool(json.loads(r["radius_excluded"])) for r in pool),
                       **{k:metric(searched,k) for k in ("coverage","mean_depth","max_depth","visit_entropy","seconds",
                                                        "simulations_per_second","neural_evals","top3_jaccard_previous")})


def factorial(rows):
    for keys,data in group(rows,"checkpoint","budget"):
        scored=[r for r in data if r["suite"]=="new" and r["correct"]!="" and r["mode"]!="C2"]
        rates={}
        for (mode,),pool in group(scored,"mode"):
            rates[mode]=mean(int(r["correct"]) for r in pool)
        if set(rates)!={"enhanced","uniform_prior","policy_only","uniform_zero"}:
            continue
        standard,u,p,z=(rates[k] for k in ("enhanced","uniform_prior","policy_only","uniform_zero"))
        yield dict(checkpoint=keys[0], budget=int(keys[1]), boards=len(scored)//4, standard=standard,
                   value_only=u,policy_only=p,uniform_zero=z,prior_without_value=p-z,
                   prior_with_value=standard-u,value_without_prior=u-z,value_with_prior=standard-p,
                   interaction=standard-u-p+z)


def wdl(games):
    for lane in ("combined","stage","opening","color"):
        by={"combined":(),"stage":("stage",),"opening":("opening",),"color":("subject_color",)}[lane]
        for key, data in group(games,"lane","budget","subject","opponent",*by):
            outcomes=Counter(int(r["subject_reward"]) for r in data)
            clusters=[mean((int(r["subject_reward"])+1)/2 for r in rr) for _,rr in group(data,"opening","seed")]
            count=len(clusters)
            if count>1:
                rng=np.random.default_rng(527209)
                sample=rng.choice(clusters,(5000,count)).mean(1)
                lo,hi=map(float,np.quantile(sample,[.025,.975]))
            else:
                lo=hi=None
            unique=len({r["moves"] for r in data})
            yield dict(view=lane,lane=key[0],budget=key[1],subject=key[2],opponent=key[3],
                       stratum=key[4] if by else "",games=len(data),W=outcomes[1],D=outcomes[0],L=outcomes[-1],
                       score=(outcomes[1]+.5*outcomes[0])/len(data),clusters=count,unique=unique,
                       repeats=len(data)-unique,cluster_low=lo,cluster_high=hi)


def paired_budget_deltas(games, selected):
    for (subject, opponent), data in group((r for r in games if r["lane"]=="sim"),"subject","opponent"):
        scores={}
        for (budget,opening,seed), rows in group(data,"budget","opening","seed"):
            assert len(rows)==2 and {r["subject_color"] for r in rows}=={"black","white"}
            scores.setdefault(int(budget),{})[opening,seed]=mean((int(r["subject_reward"])+1)/2 for r in rows)
        reference=scores.get(128,{})
        for budget in sorted({512,selected,2048,4096} & scores.keys()):
            current=scores[budget]
            common=sorted(reference.keys() & current.keys())
            if not common:
                continue
            deltas=[current[key]-reference[key] for key in common]
            if len(deltas)>1:
                rng=np.random.default_rng(527209)
                samples=rng.choice(deltas,(5000,len(deltas))).mean(1)
                lo,hi=map(float,np.quantile(samples,[.025,.975]))
            else:
                lo=hi=None
            yield dict(subject=subject,opponent=opponent,reference=128,budget=budget,
                       clusters=len(common),games_per_budget=2*len(common),
                       paired_score_change=mean(deltas),cluster_low=lo,cluster_high=hi,
                       openings=[opening for opening,_ in common])


def timing(games, decisions):
    by_id={r["game"]:r for r in games}
    rows=[dict(r,subject=by_id[r["game"]]["subject"],opponent=by_id[r["game"]]["opponent"],
               stage=by_id[r["game"]]["stage"]) for r in decisions]
    for view in ("combined","stage"):
        for key,data in group(rows,"lane","budget","subject","opponent","policy",*(("stage",) if view=="stage" else ())):
            active=[r for r in data if r["exact"]=="False"]
            yield dict(view=view,stage=key[5] if view=="stage" else "",lane=key[0],budget=key[1],subject=key[2],
                       opponent=key[3],policy=key[4],decisions=len(data),median_seconds=metric(data,"seconds"),
                       total_seconds=metric(data,"seconds",sum),exact=len(data)-len(active),
                       fallback=sum(r["fallback"]=="True" for r in data),
                       median_simulations=metric(active,"simulations"),median_nodes=metric(data,"nodes"),
                       completed_simulations=sum(int(r["simulations"]) for r in data),median_depth=metric(data,"max_depth"),
                       overrun_ms=1000*(metric(data,"overrun") or 0.),
                       overrun_p95_ms=1000*(metric(data,"overrun",lambda x:float(np.percentile(x,95))) or 0.))


def curves(scaling, abl, wdl_rows, costs, main, dest):
    fig, axes=plt.subplots(2,2,figsize=(10.7,6.7),layout="constrained")
    for (cp,mode),rows in group([r for r in scaling if r["suite"]=="new" and r["subset"]=="all_labeled"
                                     and r["mode"]!="raw"],"checkpoint","mode"):
        rs=sorted(rows,key=lambda r:r["budget"])
        x=[r["budget"] for r in rs]
        trace,=axes[0,0].plot(x,[r["accuracy"] for r in rs],marker="o",
                             linestyle="-" if mode=="enhanced" else "--",label=f"{cp} {mode}")
        if any(r["correction"] or r["regression"] for r in rs):
            for name, marker in (("correction","o"),("regression","x")):
                if any(r[name] for r in rs):
                    axes[0,1].plot(x,[r[name] for r in rs],marker=marker,color=trace.get_color(),
                                   linestyle="-" if name=="correction" else "--",label=f"{cp} {mode} {name}")
        if cp==main:
            for ax,key in ((axes[1,0],"mean_depth"),(axes[1,1],"coverage")):
                ax.plot(x,[r[key] for r in rs],marker="o",label=mode)
    for ax,title in zip(axes.flat,("Labeled new positions","Corrections and regressions vs raw",
                                  "Median mean tree depth","Median root coverage"),strict=True):
        ax.set(xscale="log",xlabel="Simulations",title=title)
        ax.set_xticks([64,128,256,512,1024,2048,4096],["64","128","256","512","1024","2048","4096"],fontsize=8)
        ax.legend(fontsize=7)
    axes[0,0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1,1].yaxis.set_major_formatter(PercentFormatter(1))
    save_plot(fig,dest,"scaling.png")

    fig, axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    for ax,(cp,rs) in zip(axes,group(abl,"checkpoint"),strict=True):
        for key in ("standard","value_only","policy_only","uniform_zero"):
            order=sorted(rs,key=lambda r:r["budget"])
            ax.plot([r["budget"] for r in order],[r[key] for r in order],
                    marker="x" if key=="policy_only" else "o",
                    linestyle="--" if key=="policy_only" else "-",label=key.replace("_"," "))
        ax.set(xscale="log",xlabel="Simulations",ylabel="Accuracy",title=f"{cp[0]} · same new boards")
        ax.set_xticks([128,512,2048,4096],["128","512","2048","4096"])
        ax.tick_params(axis="x", which="minor", labelbottom=False)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8)
    save_plot(fig,dest,"ablation.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for ax,lane in zip(axes,("sim","time"),strict=True):
        screen=[r for r in wdl_rows if r["view"]=="stage" and r["stratum"]==f"{lane}_screen"]
        for (opponent,),points in group(screen,"opponent"):
            rs=sorted(points,key=lambda r:float(r["budget"]))
            if lane=="sim":
                x=[int(r["budget"]) for r in rs]
            else:
                x=[next(c["median_seconds"] for c in costs if c["stage"]=="time_screen" and c["budget"]==r["budget"]
                        and c["subject"]==c["policy"]==r["subject"] and c["opponent"]==opponent) for r in rs]
            ax.plot(x,[r["score"] for r in rs],marker="o",label=opponent)
        ax.set(xscale="log",xlabel="Simulation cap" if lane=="sim" else "Median actual seconds per decision",
               ylabel="Win + half draw fraction",title=f"{lane.title()} · common screen openings",ylim=(-.05,1.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_xticks([128,512,2048,4096],["128","512","2048","4096"])
    axes[1].set_xticks([.1,.5,1,2,5],["0.1","0.5","1","2","5"])
    for ax in axes:
        ax.tick_params(axis="x", which="minor", labelbottom=False)
    axes[1].legend(fontsize=8)
    save_plot(fig,dest,"matches.png")


def run(work,dest):
    dest.mkdir(parents=True,exist_ok=True)
    cases=json.loads((work/"cases.json").read_text(encoding="utf-8"))
    proof=json.loads((work/"proof_audit.json").read_text(encoding="utf-8"))
    config=json.loads((work/"match_config.json").read_text(encoding="utf-8"))
    if proof["cases"]!={k:sorted(v["correct"]) for k,v in cases["cases"].items() if v["suite"]=="new"}:
        raise ValueError("Independent proof audit must cover all new positions")
    frozen=json.loads((work/"fixed_config.json").read_text(encoding="utf-8"))
    if config["checkpoints"]!=frozen["models"]:
        raise ValueError("Fixed and paired evaluations used different models")
    games,decisions=(read(work/f"{n}.csv") for n in ("games","decisions"))
    check_cases(cases)
    check_games(config,games,decisions)
    fixed=read(work/"scaling.csv")
    variants=read(work/"ablation.csv")
    for r in fixed+variants:
        visited=int(r["visits"])
        assert (not r["root_reason"] or visited==0 and r["fallback"]=="False")
        assert r["mode"]=="raw" or visited==int(r["budget"]) or bool(r["root_reason"])
    scaling=list(fixed_summary(fixed))
    absum=list(fixed_summary(variants))
    ablation=list(factorial(variants))
    for r in games:
        r["subject_color"]="black" if r["subject"]==r["black"] else "white"
    results=list(wdl(games))
    costs=list(timing(games,decisions))
    paired=list(paired_budget_deltas(games,config["expanded_sim_budget"]))
    for name,rows in (("scaling_summary",scaling),("ablation_summary",absum),("factorial",ablation),
                      ("wdl",results),("paired_budget_deltas",paired),("efficiency",costs)):
        write_csv(dest/f"{name}.csv",rows)
    repeats=Counter(sha256(r["moves"].encode()).hexdigest() for r in games)
    write_csv(dest/"trajectory_counts.csv",[dict(sha256=k,count=n) for k,n in sorted(repeats.items())])
    for name in ("cases.json","proof_audit.json","fixed_config.json","match_config.json","scaling.csv","ablation.csv",
                 "games.csv","decisions.csv","fixed_exit.json","match_exit.json"):
        shutil.copyfile(work/name,dest/name)
    probe=work/"single_board_cost.csv"
    if probe.exists():
        shutil.copyfile(probe,dest/probe.name)
    for name in ("fixed_first_exit.json","preflight.log","final_preflight.log","fixed.log","matches.log","regression.log",
                 "real_model_check.log"):
        path=work/name
        if path.exists():
            content=path.read_text(encoding="utf-8-sig").replace(str(Path.cwd())+"\\","")
            (dest/name).write_text(content,encoding="utf-8")
    curves(scaling,ablation,results,costs,config["chosen"],dest)
    print(f"Validated {len(cases['cases'])} boards, {len(fixed)} scaling rows, {len(variants)} ablation rows, "
          f"{len(games)} games and {len(decisions)} independently replayed moves.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.work,args.output)


if __name__=="__main__":
    main()
