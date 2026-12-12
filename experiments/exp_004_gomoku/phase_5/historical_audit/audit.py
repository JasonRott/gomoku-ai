"""Audit archived Enhanced self-play labels against short tactical proofs."""
import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import file_digest
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ...core.board import Board
from ...learning.checkpoints import load_model
from ...learning.neural import device_for
from ...phase_3.enhanced.runtime import lock, verify
from ...phase_4.candidates import radius_masks
from ...phase_4a.pilot import write_csv
from ..batched import BatchInference, enhanced_candidates, puct_requests, root_geometry
from ..curriculum import canonical, reconstruct
from ..enhanced.experiment import MODE, TARGET_COLUMNS
from ..formal_audit import Trace
from ..formal_eval import drive_requests, tagged
from ..selfplay import temperature_for_ply
from ..search_effectiveness.solver import Solver, from_moves
from ..search_effectiveness.verify_cases import bounded_three


BUDGETS = (128,512,1024,2048)
ROUNDS = {"A":(300,700,1100), "B":(1380,1780,2200), "C":(2600,3260,3860)}
SEED = 620500


def classify(moves, solver):
    a,b=from_moves(moves)
    own,enemy=(a,b) if len(moves)%2==0 else (b,a)
    winning = [x.bit_length()-1 for x in solver.root_actions(own,enemy,3)]
    if winning:
        return 1,winning
    if solver.attack(enemy,own,3) and not solver.short_defenses(own,enemy):
        return -1,[]
    return None,[]


def verify_proof(state, value, wins):
    cells=np.asarray(state.cells,dtype=np.int8)
    side=state.player
    if value==1:
        assert bounded_three(cells,side)==set(wins)
    elif value==-1:
        for a in np.flatnonzero(cells==0):
            cells[a]=side
            assert bounded_three(cells,-side,existence=True), int(a)
            cells[a]=0


def select(games):
    rng=np.random.default_rng(SEED)
    selected=[]
    seen=set()
    for stage, rounds in ROUNDS.items():
        pools=defaultdict(list)
        for n in rounds:
            for idx in range(n,n+20):
                g=games[idx]
                for ply,target in enumerate(g["targets"],g["initial_ply"]):
                    if target[0]=="search" and ply>=5:
                        pools[n].append((idx,ply))
        counts=defaultdict(int)
        solver=Solver()
        extras=[]
        # Round-robin across the preselected frozen snapshots within a stage.
        queues=[iter(rng.permutation(pools[n])) for n in rounds]
        active=queues[:]
        while active and any(counts[v]<quota for v,quota in ((1,9),(-1,4),(None,7))):
            for queue in active[:]:
                entry=next(queue,None)
                if entry is None:
                    active.remove(queue)
                    continue
                idx,ply=map(int,entry)
                g=games[idx]
                if any(row["index"]==idx for row in selected):
                    continue
                moves=g["moves"][:ply]
                state=reconstruct(moves)
                key=canonical(state)
                if key in seen:
                    continue
                value,wins=classify(moves,solver)
                row=dict(index=idx,ply=ply,round=idx//20*20,stage=stage,exact=value,correct=wins)
                if counts[value]>={1:9,-1:4,None:7}[value]:
                    extras.append((row,key))
                    continue
                verify_proof(state,value,wins)
                counts[value]+=1
                seen.add(key)
                selected.append(row)
        used={row["index"] for row in selected}
        for row,key in sorted(extras,key=lambda pair:pair[0]["exact"] is None):
            if sum(counts.values())==20:
                break
            if key in seen or row["index"] in used:
                continue
            verify_proof(reconstruct(games[row["index"]]["moves"][:row["ply"]]),row["exact"],row["correct"])
            counts[row["exact"]]+=1
            seen.add(key)
            used.add(row["index"])
            selected.append(row)
        logging.info("Stage %s selected +1/-1/unknown: %d/%d/%d",stage,counts[1],counts[-1],counts[None])
    return selected


def provenance(game, samples, ply):
    """Advance the historic streams with genuine replay vectors and logged action sets."""
    search=np.random.default_rng(game["search_seed"])
    action=np.random.default_rng(game["game_seed"])
    board=Board.from_snapshot(reconstruct(game["opening"]["moves"]))
    masks=radius_masks(board.size)
    for offset,target in enumerate(game["targets"]):
        state=board.snapshot()
        current=game["initial_ply"]+offset
        if current==ply:
            return deepcopy(search.bit_generator.state),deepcopy(action.bit_generator.state)
        raw=samples[offset]
        tactic=enhanced_candidates(board,root_geometry(state,masks))
        options=tactic.actions
        assert len(options)==target[6] and (tactic.reason or "search")==target[0]
        if tactic.reason:
            chosen=int(action.choice(options))
        else:
            search.dirichlet(np.full(len(options),.03))
            pi=np.frombuffer(raw.policy,np.float32)[list(options)]
            assert np.isclose(pi.sum(),1) and raw.policy_valid
            chosen=int(action.choice(options,p=pi.astype(float))) if temperature_for_ply(current) else int(
                action.choice(np.asarray(options)[pi==pi.max()]))
        assert chosen==game["moves"][current], (game["game_index"],current,chosen,game["moves"][current])
        board.make(chosen)
    raise ValueError("Invalid historical ply")


def generators(item):
    streams=[]
    for key in ("search_state","action_state"):
        rng=np.random.default_rng()
        rng.bit_generator.state=deepcopy(item[key])
        streams.append(rng)
    return streams


def vector(weights):
    pi=np.zeros(225)
    for a,weight in weights.items():
        pi[a]=weight
    return pi


def metrics(pi, correct):
    positive=pi[pi>0]
    return dict(mass=float(pi[correct].sum()) if correct else None,
                rank=1+int(np.count_nonzero(pi>pi[correct].max())) if correct else None,
                top1=int(pi.argmax()), entropy=float(-np.sum(positive*np.log(positive))),
                distribution=pi.tolist())


def fixed(item):
    state=reconstruct(item["moves"])
    legal=state.legal_actions()
    started=perf_counter()
    prior,value=yield item["round"],(state,legal)
    full=vector(dict(zip(legal,prior,strict=True)))
    raw=metrics(full,item["correct"])
    board=Board.from_snapshot(state)
    candidates=enhanced_candidates(board,root_geometry(state,radius_masks(state.size))).actions
    restricted=vector({a:full[a] for a in candidates})
    prior_metrics=metrics(restricted/restricted.sum(),item["correct"])
    rec=dict(**item["export"],prediction=float(value),candidate_prior_mass=prior_metrics["mass"],
             candidate_prior_rank=prior_metrics["rank"],candidate_prior_entropy=prior_metrics["entropy"])
    observed=metrics(item["historical_policy"],item["correct"])
    rows=[dict(**rec,method="raw",budget=0,root_value=None,seconds=perf_counter()-started,neural_evals=1,**raw),
          dict(**rec,method="archive",budget=128,root_value=None,seconds=None,neural_evals=None,**observed)]
    search,action=generators(item)
    snapshots={}
    answer=yield from tagged(
        puct_requests(state,search,simulations=max(BUDGETS),noise=True,enhanced=True,beta=item["beta"],
                      action_rng=action,temperature=temperature_for_ply(item["ply"]),collect_metrics=True,
                      detailed=True,checkpoints=BUDGETS[:-1],observe=snapshots.__setitem__),item["round"])
    snapshots[max(BUDGETS)]=answer
    for n,d in snapshots.items():
        diag=d.diagnostics
        assert diag["simulations"]==n and not diag["fallback"]
        pi=vector(diag["visits"])/n
        rows.append(dict(**rec,method="reconstructed",budget=n,root_value=diag["root_value"],
                         seconds=diag["seconds"],neural_evals=diag["inference_calls"],**metrics(pi,item["correct"])))
    for r in rows:
        r["top1_correct"]=(r["top1"] in item["correct"]) if item["correct"] else None
        r["historical_tv"]=float(.5*np.abs(np.asarray(r["distribution"])-item["historical_policy"]).sum())
    return rows


def continuation(item,budget):
    board=Board.from_snapshot(reconstruct(item["moves"]))
    trace=Trace()
    moves=list(item["moves"])
    for a in moves:
        trace.place(a)
    side=board.player
    search,action=generators(item)
    simulations=0
    started=perf_counter()
    while board.winner is None:
        d=yield from tagged(puct_requests(board.snapshot(),search,simulations=budget,noise=True,enhanced=True,
                                          beta=item["beta"],action_rng=action,
                                          temperature=temperature_for_ply(len(moves))),item["round"])
        simulations+=d.diagnostics["simulations"]
        board.make(d.action)
        trace.place(d.action)
        moves.append(d.action)
    assert trace.winner==board.winner
    return dict(id=item["export"]["id"],stage=item["stage"],budget=budget,moves=moves,initial_ply=item["ply"],
                side=side,winner=board.winner,terminal_outcome=board.winner*side,
                simulations=simulations,seconds=perf_counter()-started)


def exact_controls(games):
    rows=[]
    for stage,rounds in ROUNDS.items():
        found=set()
        for g in games[rounds[0]:rounds[0]+20]:
            trace=Trace()
            for a in g["moves"][:g["initial_ply"]]:
                trace.place(a)
            for ply,t in enumerate(g["targets"],g["initial_ply"]):
                if t[2]=="exact" and t[3] not in found:
                    side=trace.side
                    if t[3]==1:
                        assert trace.targets[side] and g["moves"][ply] in trace.targets[side]
                    else:
                        assert not trace.targets[side] and len(trace.targets[-side])>=2
                    assert t[4]==g["winner"]*side
                    rows.append(dict(id=f'{g["game_index"]}/{ply}',stage=stage,moves=g["moves"][:ply],
                                     side=side,exact=t[3],value_source=t[2],value_target=t[3],
                                     terminal_outcome=t[4],policy_valid=t[1]))
                    found.add(t[3])
                trace.place(g["moves"][ply])
            if found=={-1,1}:
                break
    return rows


def prepare(run, games, selected):
    paths={}
    for path in run.glob("transition_*.json"):
        doc=json.loads(path.read_text(encoding="utf-8"))
        paths[doc["metadata"]["stats"]["games"]]=path
    jobs, models = [], {}
    for n in sorted({r["round"] for r in selected}):
        before=verify(paths[n])
        after=verify(paths[n+20])
        base=before["metadata"]["stats"]["transitions"]
        assert before["metadata"]["training_mode"]==MODE and before["metadata"]["config"]["simulations"]==128
        full=torch.load(paths[n+20].with_suffix(".resume.pt"),map_location="cpu",weights_only=False)
        replay=full["replay"]
        models[n]=before
        for idx in range(n,n+20):
            g=games[idx]
            assert g["game_index"]==idx+1 and before["metadata"]["stats"]["version"]==g["version"]
            chosen=[r for r in selected if r["index"]==idx]
            if chosen:
                samples=[]
                for i,target in enumerate(g["targets"],1):
                    seq=base+i
                    sample,version,stage,family,stored=replay.items[(seq-1)%replay.capacity]
                    t=dict(zip(TARGET_COLUMNS,target,strict=True))
                    assert (version,stage,family,stored)==(g["version"],g["stage"],g["opening"]["family"],seq)
                    assert (t["source"],t["policy_valid"],t["value_source"]=="exact",t["value_target"],t["terminal_outcome"])==(
                        sample.source,sample.policy_valid,sample.exact,sample.outcome,sample.terminal_outcome)
                    samples.append(sample)
                for entry in chosen:
                    ply=entry["ply"]
                    moves=g["moves"][:ply]
                    state=reconstruct(moves)
                    sample=samples[ply-g["initial_ply"]]
                    pi=np.frombuffer(sample.policy,np.float32).astype(float)
                    assert sample.board==(np.asarray(state.cells,np.int8)*state.player).tobytes()
                    assert np.isclose(pi.sum(),1) and not pi[np.asarray(state.cells)!=0].any()
                    assert sample.terminal_outcome==g["winner"]*state.player
                    search,action=provenance(g,samples,ply)
                    export=dict(id=f'{idx+1}/{ply}',stage=g["stage"],version=g["version"],frozen_games=n,
                                moves=moves,exact=entry["exact"],proof_actions=entry["correct"],
                                beta=g["beta"],side=state.player,observed_action=g["moves"][ply],
                                value_target=sample.outcome,value_source="exact" if sample.exact else "terminal",
                                terminal_outcome=sample.terminal_outcome)
                    jobs.append(dict(**entry,moves=moves,historical_policy=pi,search_state=search,action_state=action,
                                     export=export,beta=g["beta"]))
            base+=g["positions"]
        assert base==after["metadata"]["stats"]["transitions"]
    return jobs,models,paths


def run(root,output):
    start=perf_counter()
    run=root/"enhanced_az/formal"
    source=run/"games.jsonl"
    games=[json.loads(r) for r in source.read_text(encoding="utf-8").splitlines()]
    assert len(games)==4000
    selected=select(games)
    jobs, manifests, paths = prepare(run,games,selected)
    write_csv(output/"exact_controls.csv",exact_controls(games))
    with source.open("rb") as stream:
        digest=file_digest(stream,"sha256").hexdigest()
    models={}
    device=device_for("cuda")
    for n in manifests:
        net,_=load_model(paths[n].with_suffix(".model.pt"),"az",device)
        models[n]=BatchInference(net)
    start_fixed=perf_counter()
    def progress(i,row):
        logging.info("Fixed audit scored %s [%d/%d]",row[0]["id"],i+1,len(jobs))
    rows=drive_requests([fixed(r) for r in jobs],models,on_result=progress)
    write_csv(output/"fixed.csv",[r for group in rows for r in group])
    start_play=perf_counter()
    continuations=[]
    for stage in ROUNDS:
        eligible=sorted((r for r in jobs if r["stage"]==stage and r["exact"]==1),key=lambda r:r["index"])
        continuations.extend(eligible[:2])
    def completed(i,row):
        logging.info("Completed historical continuation %s at %d simulations",row["id"],row["budget"])
    outcomes=drive_requests([continuation(r,n) for r in continuations for n in (128,2048)],models,
                            on_result=completed)
    write_csv(output/"continuations.csv",outcomes)
    config=dict(seed=SEED,rounds=ROUNDS,fixed_budgets=BUDGETS,continuation_budgets=(128,2048),alpha=.03,
                noise_weight=.25,archive_sha256=digest,manifests=manifests,positions=len(jobs),
                prepare_seconds=start_fixed-start,fixed_seconds=start_play-start_fixed,
                continuations_seconds=perf_counter()-start_play,seconds=perf_counter()-start)
    (output/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("tmp/exp004_phase5"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    with lock(args.output/".audit.lock"):
        run(args.root,args.output)


if __name__=="__main__":
    main()
