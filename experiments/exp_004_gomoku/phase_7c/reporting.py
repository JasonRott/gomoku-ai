"""Empty-board inference with seed blocks, native repeats, and regularization sensitivity."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import platform
from statistics import mean, median

import numpy as np
import scipy
from scipy.optimize import linprog

from ..final_integration.ratings import RIDGE, SCALE, design, solve
from ..final_integration.registry import Budget, REFERENCE, STRATEGIES, verified
from ..final_integration.tournament import audit
from ..phase_4a.pilot import write_csv
from ..phase_5.formal_audit import Trace
from ..phase_7b.experiment import read, write
from .benchmark import RAPFI

RANDOM_NATIVE={"random","uct","c2"}
DETERMINISTIC_NATIVE={"ab","pattern","tactical",RAPFI}


def pair(row):
    return tuple(sorted((row["black"],row["white"])))


def independent_games(rows,native_repeat_policy="deterministic"):
    """Retain repeated sampled trajectories. Collapse native repeats within an ordered seat assignment."""
    parent={}
    known={}
    kept=[]

    def root(key):
        while parent[key]!=key:
            key=parent[key]
        return key

    for r in rows:
        key=(pair(r),int(r["seed"]))
        parent.setdefault(key,key)
        seats=set(pair(r))
        fold=(seats<=DETERMINISTIC_NATIVE if native_repeat_policy=="deterministic" else
              not (seats&RANDOM_NATIVE) if native_repeat_policy=="sensitivity" else False)
        if r["cohort"]=="Native" and fold:
            identity=(r["black"],r["white"],r["trajectory"])
            if identity in known:
                parent[root(key)]=root(known[identity])
                continue
            known[identity]=key
        kept.append((r,key))
    return [(r,root(key)) for r,key in kept]


def separation(x,y):
    facts=x[y!=.5]*(2*y[y!=.5,None]-1)
    if not len(facts):
        return False
    sign_constraints=np.vstack((-facts,-facts.sum(axis=0)))
    limits=np.r_[np.zeros(len(facts)),-1.]
    draws=x[y==.5]
    result=linprog(np.zeros(x.shape[1]),A_ub=sign_constraints,b_ub=limits,
                   A_eq=draws if len(draws) else None,b_eq=np.zeros(len(draws)) if len(draws) else None,
                   bounds=(None,None),method="highs")
    return result.success


def ratings(raw,replications=600):
    effective=independent_games(raw)
    clean=[r for r,_ in effective]
    players,x,y=design(clean,REFERENCE)
    beta=solve(x,y,RIDGE)
    weak=solve(x,y,RIDGE/4)
    strong=solve(x,y,RIDGE*4)
    _,xz,yz=design(raw,REFERENCE)
    all_seeds=solve(xz,yz,RIDGE)
    conservative=[r for r,_ in independent_games(raw,"sensitivity")]
    _,xc,yc=design(conservative,REFERENCE)
    compressed=solve(xc,yc,RIDGE)
    full_players=players+[REFERENCE]
    values=np.r_[1000+SCALE*beta[:-1],1000.]
    order=sorted(range(len(values)),key=lambda i:-values[i])
    blocks=defaultdict(dict)
    for row,(_,key) in enumerate(effective):
        blocks[key[0]].setdefault(key,[]).append(row)
    variable=[sites for sites in blocks.values() if len(sites)>1]
    supports={p:sum(len(sites) for strata,sites in blocks.items() if p in strata) for p in full_players}
    varying={p:sum(len(sites) for strata,sites in blocks.items() if p in strata and len(sites)>1)
             for p in full_players}
    draws=[]
    if variable:
        rng=np.random.default_rng(719986)
        for _ in range(replications):
            w=np.ones(len(clean),dtype=float)
            for sites in variable:
                units=list(sites.values())
                weights=np.bincount(rng.integers(len(units),size=len(units)),minlength=len(units))
                for group,n in zip(units,weights,strict=True):
                    w[group]=n
            b=solve(x,y,RIDGE,w)
            draws.append(np.r_[1000+SCALE*b[:-1],1000.,b[-1]*SCALE])
    samples=np.asarray(draws)
    ranks=1+(samples[:,:len(values),None] < samples[:,None,:len(values)]).sum(axis=2) if draws else None
    separated=separation(x,y)
    for index,i in enumerate(order):
        p=full_players[i]
        relevant=[r for r in clean if p in pair(r)]
        all_games=[r for r in raw if p in pair(r)]
        by_color={side:Counter(int(r["winner"])*(1 if side=="black" else -1) for r in relevant if r[side]==p)
                  for side in ("black","white")}
        lo=hi=rank_lo=rank_hi=chance=None
        # Most screen-only strategies have a single paired seed on each edge. Do
        # not imply such rows have measured sampling variance just from other edges.
        identifiable=bool(draws) and varying[p]>=2 and p!=REFERENCE and np.ptp(samples[:,i])>1e-6
        if identifiable:
            lo,hi=np.quantile(samples[:,i],[.025,.975])
            rank_lo,rank_hi=map(int,np.quantile(ranks[:,i],[.025,.975],method="nearest"))
            if index+1<len(order):
                d=samples[:,i]-samples[:,order[index+1]]
                chance=float(np.mean(d>0)+.5*np.mean(d==0))
        idx=lambda beta:1000+SCALE*beta[i] if p!=REFERENCE else 1000.
        c=by_color
        score=lambda side:c[side][1]/sum(c[side].values()) if sum(c[side].values()) else None
        yield dict(cohort=raw[0]["cohort"],point_order=index+1,strategy=p,elo=values[i],elo_lo=lo,elo_hi=hi,
                   rank_lo=rank_lo,rank_hi=rank_hi,above_next=chance,
                   uncertainty=("anchor" if p==REFERENCE else "conditional_seed_bootstrap" if identifiable
                                else "insufficient_independent_variation"),
                   weaker_ridge=idx(weak),stronger_ridge=idx(strong),all_seed_sensitivity=idx(all_seeds),
                   repeated_trajectory_sensitivity=idx(compressed),
                   black_elo=beta[-1]*SCALE,
                   black_lo=np.quantile(samples[:,-1],.025) if draws and np.ptp(samples[:,-1])>1e-6 else None,
                   black_hi=np.quantile(samples[:,-1],.975) if draws and np.ptp(samples[:,-1])>1e-6 else None,
                   separation=separated,raw_games=len(all_games),retained_games=len(relevant),
                   unique_trajectories=len({r["trajectory"] for r in all_games}),
                   independent_blocks=supports[p],resampled_blocks=varying[p],
                   black_w=c["black"][1],black_d=c["black"][0],black_l=c["black"][-1],black_win_rate=score("black"),
                   white_w=c["white"][1],white_d=c["white"][0],white_l=c["white"][-1],white_win_rate=score("white"))


def comparisons(raw):
    selected=defaultdict(list)
    for row,key in independent_games(raw):
        selected[pair(row)].append((row,key))
    for (a,b), group in selected.items():
        oriented=lambda r:int(r["winner"])*(1 if r["black"]==a else -1)
        c=Counter(oriented(r) for r,_ in group)
        black=Counter(oriented(r) for r,_ in group if r["black"]==a)
        white=Counter(oriented(r) for r,_ in group if r["white"]==a)
        clusters=defaultdict(list)
        for row,key in group:
            clusters[key].append((1+oriented(row))/2)
        means=np.asarray([mean(v) for v in clusters.values()])
        lo=hi=None
        if len(means)>1 and np.ptp(means)>0:
            x=np.random.default_rng(8471).choice(means,(5000,len(means))).mean(axis=1)
            lo,hi=np.quantile(x,[.025,.975])
        count=sum(pair(r)==(a,b) for r in raw)
        yield dict(cohort=raw[0]["cohort"],left=a,right=b,raw_games=count,w=c[1],d=c[0],l=c[-1],
                   left_black_w=black[1],left_black_d=black[0],left_black_l=black[-1],
                   left_white_w=white[1],left_white_d=white[0],left_white_l=white[-1],
                   distinct=len({r["trajectory"] for r,_ in group}),seed_blocks=len(means),
                   paired_score=float(means.mean()),score_lo=lo,score_hi=hi)


def summarize_moves(games,decisions):
    cohort={r["game"]:r["cohort"] for r in games}
    groups=defaultdict(list)
    for row in decisions:
        groups[cohort[row["game"]],row["policy"]].append(row)
    for (c,policy),group in sorted(groups.items()):
        def values(key, rows):
            return [float(r[key]) for r in rows if r[key] not in ("",None)]
        def stat(key,func=median,rows=group):
            v=values(key,rows)
            return func(v) if v else None
        searched=[r for r in group if r["deadline"] not in ("",None) and r["direct"]!="True"]
        yield dict(cohort=c,strategy=policy,moves=len(group),decision_median_s=stat("seconds"),
                   decision_mean_s=stat("seconds",mean),decision_p95_s=stat("seconds",lambda x:np.quantile(x,.95)),
                   searched_moves=len(searched),search_only_median_s=stat("seconds",rows=searched),
                   exact_tactical_moves=sum(r["direct"]=="True" for r in group),median_simulations=stat("simulations"),
                   median_nodes=stat("nodes"),median_neural_evals=stat("neural_evals"),max_overrun_s=stat("overrun",max),
                   deadline_overruns=sum(v>0 for v in values("overrun",group)),stop_reasons=dict(Counter(r["stop"] for r in group)),
                   fallbacks=sum(r["fallback"]=="True" for r in group),
                   exploratory_moves=sum(r["native_action"]!=r["action"] for r in group))


def csv_rows(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def matrix(ranks,pairs):
    ordered=[r["strategy"] for r in ranks]
    scores={}
    for row in pairs:
        a,b=row["left"],row["right"]
        w,d,l=row["w"],row["d"],row["l"]
        scores[a,b]=f"{w}/{d}/{l}"
        scores[b,a]=f"{l}/{d}/{w}"
    return [dict(strategy=a,**{b:scores.get((a,b),"—") for b in ordered}) for a in ordered]


def validate_replay(games,decisions,model_names):
    packed=defaultdict(list)
    for source in decisions:
        row=dict(source)
        for key in ("ply","side","action","simulations","nodes","native_action"):
            row[key]=int(row[key]) if row[key]!="" else None
        for key in ("seconds","deadline","overrun"):
            row[key]=float(row[key]) if row[key]!="" else None
        row["budget"]=json.loads(row["budget"])
        row["direct"]=row["direct"]=="True"
        row["fallback"]=row["fallback"]=="True"
        assert row["deadline"] in (3.,None)
        assert row["budget"]==dict(seconds=3.,simulations=None,nodes=None)
        if row["action"]!=row["native_action"]:
            assert row["ply"]<6 and not row["direct"] and row["selection"] in ("root_visits","legal_q","local_random")
            assert row["action"] in json.loads(row["alternatives"])
        packed[row["game"]].append(row)
    for source in games:
        row=dict(source,decisions=packed[source["game"]])
        row["initial_plies"]=int(row["initial_plies"])
        row["moves"]=json.loads(row["moves"])
        row["winner"]=int(row["winner"])
        assert row["initial_plies"]==0 and row["opening"]=="empty"
        if row["cohort"]=="Native":
            assert all(d["selection"]=="native" for d in row["decisions"])
        audit(row)
        trace=Trace()
        for d in row["decisions"]:
            if d["action"]!=d["native_action"]:
                assert not any(trace.targets.values())
            trace.place(d["action"])
    for artifact in model_names:
        verified(artifact)


def chart(lanes,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(11,7),layout="constrained")
    fig.supxlabel("Bars show conditional 95% intervals. Open circles have insufficient independent variation.",
                  fontsize=9)
    for (cohort,rows),ax in zip(lanes.items(),axes,strict=True):
        for at,row in enumerate(rows):
            limited=row["uncertainty"]=="insufficient_independent_variation"
            ax.scatter(row["elo"],at,facecolors="none" if limited else "#195884",
                       edgecolors="#195884",s=21,zorder=2)
            if row["elo_lo"] is not None:
                ax.hlines(at,row["elo_lo"],row["elo_hi"],color="#195884")
        ax.set_yticks(range(len(rows)),[row["strategy"] for row in rows],fontsize=8)
        ax.set(xlabel="Relative Elo within cohort",title=cohort+" · 3 seconds")
        ax.axvline(1000,color=".6",linestyle=":")
        ax.invert_yaxis()
    fig.savefig(path,dpi=140)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    work,out=args.work,args.output
    games=csv_rows(work/"games.csv")
    decisions=csv_rows(work/"decisions.csv")
    expected=[(plan["cohort"],a,b,seed)
              for stage in ("native","stochastic_screen","stochastic_core")
              for plan in [read(work/f"{stage}_schedule.json")] for a,b,seed in plan["jobs"]]
    actual=[(r["cohort"],r["black"],r["white"],int(r["seed"])) for r in games]
    if actual!=expected or len(set(actual))!=len(actual):
        raise ValueError("Published games differ from the frozen paired schedules")
    model_names=read(work/"config.json")["models"]
    validate_replay(games,decisions,model_names)
    pilot=csv_rows(work/"games_pilot.csv")
    validate_replay(pilot,csv_rows(work/"decisions_pilot.csv"),[])
    opening_choice=read(work/"opening_choice.json")
    prefixes=[prefix for result in opening_choice["pilot"] for prefix in result["sequences"]]
    for prefix in prefixes:
        trace=Trace()
        for action in prefix:
            trace.place(action)
        assert trace.ply==opening_choice["plies"] and trace.winner is None
    out.mkdir(parents=True,exist_ok=True)
    advance,lanes,cohort_counts=[],{},{}
    for c in ("Native","Stochastic"):
        pool=[r for r in games if r["cohort"]==c]
        result=list(ratings(pool))
        lanes[c]=result
        cohort_counts[c]=dict(games=len(pool),unique_trajectories=len({r["trajectory"] for r in pool}),
                              seed_blocks=len({key for _,key in independent_games(pool)}))
        write_csv(out/f"elo_{c.lower()}.csv",result)
        head_to_head=list(comparisons(pool))
        write_csv(out/f"head_to_head_{c.lower()}.csv",matrix(result,head_to_head))
        advance.extend(head_to_head)
    write_csv(out/"matchups.csv",advance)
    write_csv(out/"rapfi_benchmark.csv",[r for r in advance if RAPFI in (r["left"],r["right"])])
    write_csv(out/"decision_efficiency.csv",list(summarize_moves(games,decisions)))
    policy_settings={}
    game_cohort={r["game"]:r["cohort"] for r in games}
    budget=Budget(seconds=3.)
    for policy in sorted({r["policy"] for r in decisions}):
        strategy=STRATEGIES.get(policy)
        stochastic=[r for r in decisions if r["policy"]==policy and game_cohort[r["game"]]=="Stochastic" and int(r["ply"])<6]
        policy_settings[policy]=dict(artifact=strategy.artifact if strategy else "Rapfi-250615",
                                     method=strategy.method if strategy else "Gomocup",
                                     native_budget_s=budget.seconds if not strategy or strategy.searches else None,
                                     puct_temperature=budget.prior_temperature if strategy and strategy.method in ("p0","pv") else None,
                                     training_noise=budget.noise,training_visit_sampling=budget.sample_visits,
                                     opening_decisions=dict(Counter(r["selection"] for r in stochastic)),
                                     sampled_changes=sum(r["native_action"]!=r["action"] for r in stochastic))
    write(out/"strategy_settings.json",policy_settings)
    for name in ("config.json","opening_choice.json","rapfi_smoke.json","allocation.json","games.csv","decisions.csv",
                 "games_pilot.csv","decisions_pilot.csv","native_schedule.json","stochastic_screen_schedule.json",
                 "stochastic_core_schedule.json","cost_schedule.json","opening1_schedule.json",
                 "opening2_schedule.json","opening3_schedule.json","profile_positions.json",
                 "profiling_runs.csv","profiling_functions.csv","profiling_inline.json"):
        (out/name).write_bytes((work/name).read_bytes())
    completion=read(work/"complete.json")
    elapsed=completion.get("final_invocation_seconds")
    if (work/"exit.json").exists():
        timing=read(work/"exit.json")
        elapsed=(datetime.fromisoformat(timing["ended"])-datetime.fromisoformat(timing["began"])).total_seconds()
    write(out/"verification.json",dict(official_games=len(games),official_plies=len(decisions),wall_seconds=elapsed,
                                       independent_replay=len(games),verified_model_hashes=len(model_names),
                                       replayed_pilot_games=len(pilot),replayed_pilot_prefixes=len(prefixes),
                                       cohorts=cohort_counts,completed=completion))
    write(out/"runtime.json",dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                                  system=platform.system(),release=platform.release(),processor=platform.processor()))
    chart(lanes,out/"elo_intervals.png")


if __name__=="__main__":
    main()
