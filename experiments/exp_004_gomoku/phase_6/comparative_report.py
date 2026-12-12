"""Audit original archives and summarize incomparable budgets as separate cohorts."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from ..phase_4a.pilot import write_csv
from ..phase_5.formal_audit import Trace
from ..phase_5.formal_report import save_plot
from ..phase_5.search_effectiveness.report import group, wdl
from .comparative import AB, C2, DDQN, ENHANCED, PATTERN, PHASE, PHASE5B, PURE, RAW
from .evaluate import ratings
from .neural_ab import AB_P, AB_PV


ORIGINAL = "Original DDQN"
OLD_AZ = "Original AZ 4000"
POLICIES = ("Random","Tactical",PATTERN,AB,ORIGINAL,DDQN,C2,OLD_AZ,RAW,PURE,ENHANCED,AB_P,AB_PV)
ALIASES = {"original_1000000":ORIGINAL,"enhanced_1000000":DDQN,"AB1000":AB,"O-4000":OLD_AZ,
           "AZ-4000":OLD_AZ,"E-2400":ENHANCED,"C2 Tactical-filtered MCTS":C2,"Pattern":PATTERN}
DECISION_FIELDS = ("seconds","simulations","nodes","completed_depth","max_depth","mean_depth","limit","overrun",
                   "exact","fallback","expanded","cutoffs","exact_leaves","inference_seconds","neural_evals")


def read(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def alias(name):
    return ALIASES.get(name,name)


class Ledger:
    def __init__(self):
        self.games=[]
        self.decisions=[]
        self.phase3_costs=[]
        self.keys=set()
        self.sources={}

    def track(self,path):
        with path.open("rb") as stream:
            self.sources[path.as_posix()]=file_digest(stream,"sha256").hexdigest()

    def add(self, *, source, identifier, cohort, opening, seed, black, white, prefix, moves, winner, decisions=()):
        black,white=map(alias,(black,white))
        assert moves[:len(prefix)]==prefix
        key=(cohort,black,white,tuple(prefix),seed)
        if key in self.keys:
            return
        self.keys.add(key)
        trace=Trace()
        for action in prefix:
            trace.place(action)
        assert not decisions or len(decisions)==len(moves)-len(prefix)
        for i,action in enumerate(moves[len(prefix):],len(prefix)):
            assert trace.winner is None
            if decisions:
                row=decisions[i-len(prefix)]
                expected=black if trace.side==1 else white
                assert (int(row["ply"]),int(row["side"]),int(row["action"]),alias(row["policy"]))==(i,trace.side,action,expected)
                if row.get("limit"):
                    budget=float(cohort.split("/")[1])
                    assert float(row["limit"])==budget and abs(float(row["overrun"])-max(0,float(row["seconds"])-budget))<1e-8
                if row.get("search_budget") and row["exact"]=="False" and cohort.startswith("sim/"):
                    assert int(row["simulations"])==int(row["search_budget"])
                if row.get("node_budget"):
                    assert int(row["nodes"])<=int(row["node_budget"])
                if row.get("exact")=="True":
                    assert int(row.get("simulations",0))==0 and row.get("fallback")!="True"
                opportunity,hit=trace.tactical(action)
                if row.get("opportunity"):
                    assert row["opportunity"]==opportunity and row.get("hit",row.get("tactical_hit"))==str(hit)
                data={k:row.get(k,"") for k in DECISION_FIELDS}
                self.decisions.append(dict(game=len(self.games),source=source,cohort=cohort,opening=opening,
                                           ply=i,color=trace.side,policy=expected,action=action,**data))
            trace.place(action)
        assert trace.winner==winner
        self.games.append(dict(game=len(self.games),source=source,original_id=identifier,cohort=cohort,opening=opening,
                               seed=seed,black=black,white=white,prefix=len(prefix),winner=winner,
                               moves=json.dumps(moves,separators=(",",":"))))


def current(ledger,root,label,config_name):
    gp,dp,cp=(root/n for n in ("games.csv","decisions.csv",config_name))
    for file in (gp,dp,cp):
        ledger.track(file)
    config=doc(cp)
    starts=config["starts"]
    games,by_game=read(gp),dict(group(read(dp),"game"))
    if label.startswith("new"):
        expected=Counter((lane,a if not swap else b,b if not swap else a,name,seed)
                         for block in config["schedule"] for lane,a,b,name,seed,swap in block)
        observed=Counter((f'{g["lane"]}/{g["budget"]}',g["black"],g["white"],g["opening"],int(g["seed"])) for g in games)
        assert expected==observed
    for row in games:
        if row["budget"] not in (("0.1","1","5") if row["lane"]=="time" else ("128","2048")):
            continue
        if row["black"] not in POLICIES or row["white"] not in POLICIES:
            continue
        ledger.add(source=label,identifier=row["game"],cohort=f'{row["lane"]}/{row["budget"]}',opening=row["opening"],
                   seed=int(row["seed"]),black=row["black"],white=row["white"],prefix=starts[row["opening"]],
                   moves=json.loads(row["moves"]),winner=int(row["winner"]),decisions=by_game[row["game"],])


def historical(ledger):
    base=PHASE/"phase_3/enhanced/results/supplementary_evaluation"
    config=doc(base/"complete.json")
    assert config["searches"]["AB1000"]["nodes"]==1000 and config["searches"]["AB1000"]["depth"]==4
    official=doc(PHASE5B/"match_config.json")
    assert config["models"]["enhanced_1000000"]["sha256"]==official["teacher_sha256"]
    starts={(family,str(n)):moves for family,n,moves in config["openings"]}
    for file in (base/"complete.json",base/"games.csv"):
        ledger.track(file)
    for i,r in enumerate(read(base/"games.csv")):
        seats={r["black"],r["white"]}
        if not seats <= {"Random","Tactical",PATTERN,"Pattern","original_1000000","enhanced_1000000","AB1000"}:
            continue
        ledger.add(source="phase3",identifier=i,cohort="phase3/depth4-node1000",
                   opening=f'{r["family"]}_{r["opening"]}',seed=config["seed"],black=r["black"],white=r["white"],
                   prefix=starts[r["family"],r["opening"]],moves=list(map(int,r["moves"].split())),winner=int(r["winner"]))
        for role in ("black","white"):
            calls=int(r[role+"_calls"])
            if calls:
                seconds=float(r[role+"_seconds"])
                search=json.loads(r[role+"_search"])
                ledger.phase3_costs.append(dict(game=ledger.games[-1]["game"],policy=alias(r[role]),
                                               opening=f'{r["family"]}_{r["opening"]}',role=role,
                                               calls=calls,seconds=seconds,mean_decision_seconds=seconds/calls,
                                               median_nodes=median(n for n,_ in search) if search else None,
                                               median_depth=median(d for _,d in search) if search else None))
    for folder,label,opt,checkpoint in (("formal_4000","original_az","external","4000"),
                                        ("enhanced","enhanced_az","sim","2400")):
        root=PHASE/"phase_5/results"/folder
        gp,dp,cp=(root/n for n in ("games.csv","decisions.csv","evaluation_config.json"))
        for file in (gp,dp,cp):
            ledger.track(file)
        config=doc(cp)
        assert not config["noise"] and not config.get("temperature_sampling",config.get("temperature"))
        assert not config.get("pattern_guidance",False)
        if label=="enhanced_az":
            assert config["checkpoints"]["2400"]["sha256"]==official["checkpoints"]["2400"]["sha256"]
        else:
            assert config["checkpoints"]["4000"]["sha256"]==doc(
                PHASE/"phase_5/results/enhanced/evaluation_config.json")["original"]["4000"]["sha256"]
        decisions=dict(group(read(dp),"game"))
        for r in read(gp):
            if r["checkpoint"]!=checkpoint or r["lane"]!=opt or alias(r["black"]) not in POLICIES or alias(r["white"]) not in POLICIES:
                continue
            ledger.add(source=label,identifier=r["game"],cohort="sim/128",opening=r["opening"],seed=int(r["seed"]),
                       black=r["black"],white=r["white"],prefix=config["openings"][r["opening"]],
                       moves=json.loads(r["moves"]),winner=int(r["winner"]),decisions=decisions[r["game"],])


def directed(games):
    for g in games:
        lane,budget=g["cohort"].split("/")
        for own,rival,sign in ((g["black"],g["white"],1),(g["white"],g["black"],-1)):
            yield dict(**g,lane=lane,budget=budget,subject=own,opponent=rival,subject_reward=sign*g["winner"],
                       stage=g["source"],subject_color="black" if sign==1 else "white")


def elos(games):
    for (cohort,), block in group(games,"cohort"):
        links=defaultdict(set)
        for g in block:
            a,b=g["black"],g["white"]
            links[a].add(b)
            links[b].add(a)
        remaining=set(links)
        component=0
        while remaining:
            players=set()
            frontier=[min(remaining)]
            while frontier:
                p=frontier.pop()
                players.add(p)
                frontier.extend(links[p]-players)
            remaining-=players
            component+=1
            included=[g for g in block if g["black"] in players]
            for p,elo in ratings(sorted(players),included).items():
                yield dict(cohort=cohort,component=component,policy=p,elo=elo,
                           games=sum(p in (g["black"],g["white"]) for g in included),component_games=len(included))


def efficiency(games, decisions):
    by_id={g["game"]:g for g in games}
    expanded=[dict(**r,opponent=by_id[r["game"]]["white" if r["color"]==1 else "black"]) for r in decisions]
    for (cohort,source,policy,rival),rows in group(expanded,"cohort","source","policy","opponent"):
        values=[float(r["seconds"]) for r in rows]
        def summary(key):
            nums=[float(r[key]) for r in rows if r[key] not in ("",None)]
            return median(nums) if nums else None
        def rate(key):
            vals=[float(r[key])/float(r["seconds"]) for r in rows if r[key] not in ("",None) and float(r[key])>0]
            return median(vals) if vals else None
        yield dict(cohort=cohort,source=source,policy=policy,opponent=rival,decisions=len(rows),mean_latency=mean(values),
                   median_latency=median(values),median_simulations=summary("simulations"),median_nodes=summary("nodes"),
                   median_simulations_per_second=rate("simulations"),median_nodes_per_second=rate("nodes"),
                   median_completed_depth=summary("completed_depth"),median_tree_max_depth=summary("max_depth"),
                   median_neural_seconds=summary("inference_seconds"),median_neural_calls=summary("neural_evals"),
                   fallback=sum(r["fallback"]=="True" for r in rows),direct=sum(r["exact"]=="True" for r in rows),
                   max_overrun=max((float(r["overrun"]) for r in rows if r["overrun"]),default=None))


def plots(games,costs,wdls,dest):
    by={(r["lane"],r["budget"],r["subject"],r["opponent"]):r for r in wdls if r["view"]=="combined"}
    fig, axes=plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    for ax,subject in zip(axes,(ENHANCED,AB),strict=True):
        rivals=(DDQN,PURE,ENHANCED,AB,AB_P,AB_PV,RAW)
        for rival,marker in zip(rivals,("o","s","^","d","v","P","x"),strict=True):
            points=[]
            for t in ("0.1","1","5"):
                lane=f"time/{t}"
                row=by.get(("time",t,subject,rival))
                samples=[float(d["seconds"]) for d in costs if d["cohort"]==lane and d["policy"]==subject
                         and (g:=games[d["game"]])["black" if d["color"]==-1 else "white"]==rival]
                if row and samples:
                    points.append((median(samples),row["score"]))
            if points:
                ax.plot([p[0] for p in points],[p[1] for p in points],marker=marker,label=rival)
        ax.set(xscale="log",xlabel="Median full decision seconds",ylim=(-.07,1.12),title=subject)
        ax.set_xticks([.1,1,5],["0.1","1","5"])
        ax.tick_params(axis="x",which="minor",labelbottom=False)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=7,loc="best")
    axes[0].set_ylabel("Wins + half draws / games")
    save_plot(fig,dest,"time_strength.png")


def neural_fixed_plot(rows,dest):
    names=(AB,"AB-Tactical",AB_P,AB_PV,ENHANCED)
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for ax,key,title in zip(axes.flat,("hit","median_depth","median_nodes","median_neural_seconds"),
                            ("Correct / 35","Completed AB depth or Max PUCT depth",
                             "Median Alpha-Beta nodes","Median Neural inference seconds"),strict=True):
        for i,budget in enumerate((.1,1.)):
            cells={r["policy"]:r for r in rows if float(r["budget"])==budget}
            xs=[n for n,name in enumerate(names) if cells[name][key] is not None]
            ax.bar([n+(i-.5)*.33 for n in xs],[cells[names[n]][key] for n in xs],width=.33,label=f"{budget:g} s")
        ax.set_xticks(range(len(names)),names,rotation=15,ha="right",fontsize=8)
        ax.set_title(title)
    axes[0,0].legend()
    save_plot(fig,dest,"neural_ab.png")


def fixed_results(rows):
    cases=doc(PHASE5B/"cases.json")["cases"]
    proof=doc(PHASE5B/"proof_audit.json")["cases"]
    legal={name:set(range(225))-set(r["moves"]) for name,r in cases.items() if name in proof and proof[name]}
    assert len(rows)==len(legal)*2*5
    seen=set()
    for r in rows:
        name,action=r["case"],int(r["action"])
        assert action in legal[name] and str(action in proof[name])==r["correct"]
        assert r["goal"]==cases[name]["goal"]
        seen.add((name,r["limit"],r["policy"]))
    assert len(seen)==len(rows)
    for (budget,policy),pool in group(rows,"limit","policy"):
        for subset,data in [("all",pool),*((g[0],items) for g,items in group(pool,"goal"))]:
            def med(key):
                values=[float(r[key]) for r in data if r[key]]
                return median(values) if values else None
            yield dict(budget=budget,policy=policy,subset=subset,n=len(data),hit=sum(r["correct"]=="True" for r in data),
                       median_seconds=med("seconds"),median_depth=med("depth"),median_nodes=med("nodes"),
                       median_cutoff_rate=med("cutoff_rate"),median_neural_evals=med("neural_evals"),
                       median_neural_seconds=med("neural_seconds"),median_simulations=med("simulations"),
                       fallback=sum(r["fallback"]=="True" for r in data))


def run(work,dest):
    dest.mkdir(parents=True,exist_ok=True)
    ledger=Ledger()
    current(ledger,work/"comparative","new_core","config.json")
    current(ledger,work/"neural","new_neural_ab","config.json")
    current(ledger,PHASE5B,"phase5b","match_config.json")
    historical(ledger)
    games,decisions=ledger.games,ledger.decisions
    scores=list(wdl(list(directed(games))))
    index={(r["lane"]+"/"+r["budget"],r["subject"],r["opponent"]):f'{r["W"]}/{r["D"]}/{r["L"]}'
           for r in scores if r["view"]=="combined"}
    matrix=[dict(cohort=c,policy=p,**{q:index.get((c,p,q),"—") if p!=q else "·" for q in POLICIES})
            for c in sorted({g["cohort"] for g in games}) for p in POLICIES]
    signatures=Counter(sha256(g["moves"].encode()).hexdigest() for g in games)
    variants=read(work/"neural/fixed.csv")
    fixed=list(fixed_results(variants))
    artifacts=dict(games=games,decisions=decisions,wdl=scores,wdl_matrix=matrix,elo=list(elos(games)),
                   efficiency=list(efficiency(games,decisions)),neural_fixed=variants,neural_fixed_summary=fixed,
                   phase3_archived_costs=ledger.phase3_costs,
                   trajectories=[dict(sha256=k,count=v) for k,v in sorted(signatures.items())])
    for name,rows in artifacts.items():
        write_csv(dest/f"{name}.csv",rows)
    setup=dict(sources={str(Path(k).relative_to(Path.cwd())) if Path(k).is_absolute() else k:v for k,v in ledger.sources.items()},
               runs={name:doc(work/name/"config.json") for name in ("comparative","neural")},
               launcher={name:doc(work/name/"exit.json") for name in ("comparative","neural")},
               counts=dict(Counter(r["source"] for r in games)),distinct=len(signatures),total=len(games),decisions=len(decisions))
    (dest/"config.json").write_text(json.dumps(setup,indent=2)+"\n",encoding="utf-8")
    plots(games,decisions,scores,dest)
    neural_fixed_plot([r for r in fixed if r["subset"]=="all"],dest)
    print(f"Audited {len(games)} games and {len(decisions)} aligned decision records")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    run(args.work,args.output)


if __name__=="__main__":
    main()
