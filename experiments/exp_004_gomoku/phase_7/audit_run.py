"""Verify a completed Phase 7 run and export compact, publishable results."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path
import shutil

from ..phase_3.enhanced.runtime import verify
from ..phase_5.formal_audit import Trace
from .learning import update_credit


def document(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def summarize(run, destination):
    status=document(run/"status.json")
    if status["phase"]!="complete" or status["active_seconds"]<status["limit_seconds"]:
        raise ValueError("Formal training has not reached its requested budget")
    attempt=max((run/"attempts").iterdir(),key=lambda p:p.name)
    exit_record=document(attempt/"launcher_exit.json")
    if exit_record["exit_code"]!=0 or exit_record["conda_exit_code"]!=0:
        raise ValueError("Launcher did not exit successfully")
    paths=[run/"latest.json",*sorted(run.glob("recovery_*.json")),*sorted(run.glob("transition_*.json"))]
    manifests={path.stem:verify(path) for path in paths}
    final=manifests["latest"]["metadata"]
    stats,config=final["stats"],final["config"]
    assert not config["smoke"] and final["training_mode"]=="phase7_search_distilled_ddqn_v1"
    assert all(status[k]==stats[k] for k in ("games","transitions","updates","version"))
    recorded=document(run/"config.json")
    assert recorded["settings"]==config
    with (run/"training.jsonl").open(encoding="utf-8") as stream:
        rounds=[json.loads(line) for line in stream]
    assert len(rounds)==stats["rounds"]
    stage_totals=defaultdict(Counter)
    inputs=defaultdict(Counter)
    preferred=Counter()
    all_signatures=set()
    good=Counter()
    transitions=updates=credit=versions=0
    with (run/"games.jsonl").open(encoding="utf-8") as stream:
        for index,r in enumerate(rounds,1):
            stage=r["stage"]
            counters=stage_totals[stage]
            counters.update(rounds=1,updates=r["round_updates"])
            sources,families,actual,outcomes=Counter(),Counter(),Counter(),Counter()
            plies=simulations=0
            for seat in range(1,config["round_games"]+1):
                g=json.loads(next(stream))
                assert g["game_index"]==(index-1)*config["round_games"]+seat
                assert g["stage"]==stage and g["version"]==versions and g["transitions"]==r["transitions"]
                prefix=g["opening"]["moves"]
                family=g["opening"]["family"]
                assert g["moves"][:len(prefix)]==prefix
                assert (not prefix and family=="Empty") or (6<=len(prefix)<=12 and family!="Empty")
                assert g["learner_color"] in (-1,1)
                trace=Trace()
                for action in prefix:
                    trace.place(action)
                for action,d in zip(g["moves"][len(prefix):],g["decisions"],strict=True):
                    assert d["ply"]==trace.ply and d["side"]==trace.side
                    actor="current" if trace.side==g["learner_color"] else g["actual_opponent"]
                    assert d["actor"]==actor
                    kind,hit=trace.tactical(action)
                    source=d["source"]
                    if kind!="quiet":
                        label={"win":"immediate_win","block":"unique_defense","multiple":"multiple_threats"}[kind]
                        assert source==label and hit and d["simulations"]==0
                        good[kind]+=1
                    elif actor=="current":
                        assert d["simulations"]==config["simulations"]
                        assert 0<=d["evidence"]<=d["simulations"]
                        assert source==("search_evidence" if d["evidence"] else "no_evidence")
                        prior=d["prior"]
                        assert prior and isclose(sum(prior.values()),1.,abs_tol=1e-7)
                        assert all(0<=int(a)<225 and trace.cells[int(a)]==0 and isfinite(p) and p>=0
                                   for a,p in prior.items())
                    else:
                        assert source=="external_td" and d["evidence"]==0
                        assert d["simulations"]==(config["az_simulations"] if actor=="az" else 0)
                    sources[source]+=1
                    simulations+=d["simulations"]
                    plies+=1
                    trace.place(action)
                assert trace.winner==g["winner"]
                all_signatures.add(bytes(g["moves"]))
                outcomes[g["winner"]]+=1
                families[family]+=1
                actual[g["actual_opponent"]]+=1
                preferred[g["opponent"]]+=1
            assert (plies,simulations)==(r["round_transitions"],r["simulations"])
            assert sources==r["policy_sources"] and families==r["families"] and actual==r["opponents"]
            assert dict((str(k),v) for k,v in outcomes.items())==r["outcomes"]
            num,credit=update_credit(transitions,transitions+plies,config["warmup"],credit)
            transitions+=plies
            updates+=num
            versions+=bool(num)
            assert (transitions,updates,credit,versions)==tuple(r[k] for k in ("transitions","updates","credit","version"))
            assert r["round_updates"]==num and r["replay"]==min(transitions,config["capacity"])
            if num:
                assert all(isfinite(r[k]) for k in ("td_loss","policy_loss","gradient_norm","q_min","q_max"))
            counters.update(games=config["round_games"],transitions=plies,simulations=simulations,
                            selfplay_seconds=r["selfplay_seconds"],optimizer_seconds=r["optimizer_seconds"],
                            selfplay_cpu_seconds=r["selfplay_cpu_seconds"],selfplay_gpu_seconds=r["selfplay_gpu_seconds"],
                            inference_transfer_seconds=r["inference_transfer_seconds"])
            for key,entry in (("families",families),("outcomes",outcomes),("policy_sources",sources)):
                inputs[stage,key].update(entry)
        assert not stream.readline()
    assert (transitions,updates,credit,versions)==tuple(stats[k] for k in ("transitions","updates","credit","version"))
    stages={}
    for stage,counters in stage_totals.items():
        sources=inputs[stage,"policy_sources"]
        valid=sum(sources[k] for k in ("search_evidence","immediate_win","unique_defense"))
        stages[stage]=dict(**counters,policy_evidence_fraction=valid/counters["transitions"],
                           **{k:inputs[stage,k] for k in ("families","outcomes","policy_sources")})
    result=dict(status=status,launcher_exit=exit_record,checkpoint=final["stats"],stages=stages,
                unique_games=len(all_signatures),canonical_state_ratio=rounds[-1]["canonical_state_ratio"],
                independent_tactics=good,preferred_opponents=preferred,
                peak_gpu_bytes=max(r["gpu_peak_bytes"] for r in rounds),
                checkpoint_manifests_verified=len(manifests),source_sha256={
                    name:digest(run/name) for name in ("games.jsonl","training.jsonl","config.json")})
    destination.mkdir(parents=True,exist_ok=True)
    for name,value in (("summary.json",result),("checkpoint_manifest.json",manifests),("config.json",recorded)):
        (destination/name).write_text(json.dumps(value,indent=2)+"\n",encoding="utf-8")
    shutil.copyfile(run/"training.jsonl",destination/"training.jsonl")
    print(json.dumps(result,indent=2))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    summarize(args.run,args.output)


if __name__=="__main__":
    main()
