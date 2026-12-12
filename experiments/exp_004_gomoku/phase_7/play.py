"""One frozen round of independent learner/opponent games."""
from dataclasses import asdict
from functools import cache
from hashlib import blake2b
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ..core.board import Board
from ..core.policy import Decision
from ..learning.storage import Transition, encode
from ..phase_2.search import Config, POLICIES
from ..phase_4c.filtering import tactical_filter
from ..phase_5.batched import puct_requests
from ..phase_5.curriculum import Opening, canonical, reconstruct
from ..phase_5.enhanced.experiment import excluded_states
from ..phase_5.formal_audit import Trace
from ..phase_5.formal_eval import drive_requests, tagged
from ..phase_5.selfplay import StopRound
from ..phase_7a.evaluator import DDQNInference
from .learning import Sample, label


PHASE=Path(__file__).resolve().parents[1]
OPPONENTS=("current","frozen","historical","az","pattern","alphabeta")
WEIGHTS=(.5,.2,.15,.1,.025,.025)
FAMILIES=("Empty","Concentrated","Distributed")


@cache
def held_out():
    keys=set(excluded_states())
    source=PHASE/"phase_3/enhanced/results/supplementary_evaluation/complete.json"
    config=json.loads(source.read_text(encoding="utf-8"))
    keys.update(canonical(reconstruct(moves)) for _,_,moves in config["openings"] if moves)
    source=PHASE/"phase_5/results/search_effectiveness/cases.json"
    keys.update(canonical(reconstruct(c["moves"])) for c in json.loads(source.read_text(encoding="utf-8"))["cases"].values())
    source=PHASE/"phase_6/results/comparative/config.json"
    config=json.loads(source.read_text(encoding="utf-8"))
    for run in config["runs"].values():
        keys.update(canonical(reconstruct(moves)) for moves in run["starts"].values())
    source=PHASE/"phase_7a/results/match_config.json"
    config=json.loads(source.read_text(encoding="utf-8"))
    keys.update(canonical(reconstruct(moves)) for moves in config["starts"].values())
    return keys


def opening(rng, late):
    weights=(.70,.15,.15) if late else (.40,.30,.30)
    family=str(rng.choice(FAMILIES,p=weights))
    seed=int(rng.integers(2**63))
    local=np.random.default_rng(seed)
    if family=="Empty":
        return Opening(family,"empty_board",seed,())
    while True:
        if family=="Concentrated":
            r,c=map(int,local.integers(3,12,2))
            actions=[15*i+j for i in range(r-3,r+4) for j in range(c-3,c+4)]
        else:
            actions=range(225)
        moves=tuple(map(int,local.choice(actions,size=int(local.integers(6,13)),replace=False)))
        try:
            state=reconstruct(moves)
        except ValueError:
            continue
        if canonical(state) not in held_out():
            return Opening(family,"seeded_legal",seed,moves)


def state_identity(state):
    side,cells=canonical(state)
    return blake2b(bytes([side+1,*(c+1 for c in cells)]),digest_size=16).hexdigest()


def raw_group(wrapper):
    def infer(requests):
        q,_=wrapper.raw([s for s,_ in requests])
        if not np.isfinite(q).all():
            raise FloatingPointError("Nonfinite raw opponent Q")
        return q
    return infer


def worker(spec, *, simulations, observe):
    start,preferred,rival,side,action_seed,search_seed=spec
    board=Board.from_snapshot(reconstruct(start.moves))
    trace=Trace()
    for move in start.moves:
        trace.place(move)
    action_rng=np.random.default_rng(action_seed)
    search_rng=np.random.default_rng(search_seed)
    moves=list(start.moves)
    samples,rows,identities=[],[],[]
    while board.winner is None:
        state=board.snapshot()
        legal=state.legal_actions()
        actor="current" if state.player==side else rival
        if actor in ("current","az"):
            current=actor=="current"
            d=yield from tagged(puct_requests(state,search_rng,simulations=simulations if current else 128,
                enhanced=True,noise=current,temperature=current and len(moves)<20,action_rng=action_rng,
                collect_evidence=current),actor)
        else:
            tactical=tactical_filter(board,())
            if tactical.reason:
                d=Decision(int(action_rng.choice(tactical.actions)),dict(root_tactic=tactical.reason,candidates=tactical.actions))
            elif actor in ("pattern","alphabeta"):
                name="Pattern Heuristic" if actor=="pattern" else "Alpha-Beta"
                d=POLICIES[name](state,legal,Config(seconds=None,nodes=500),action_rng)
            elif action_rng.random()<.05:
                d=Decision(int(action_rng.choice(legal)),dict(random_exploration=True))
            else:
                q=yield actor,(state,legal)
                q=q[list(legal)]
                d=Decision(int(action_rng.choice(np.asarray(legal)[q==q.max()])))
        diag=d.diagnostics
        mask,weights,source=label(diag,legal,actor=="current")
        action=int(d.action)
        board.make(action)
        trace.place(action)
        end=board.winner is not None
        successor=board.snapshot()
        samples.append(Sample(Transition(encode(state),action,board.reward(state.player),encode(successor),end),mask,weights))
        identities.append(state_identity(state))
        rows.append(dict(ply=len(moves),side=state.player,actor=actor,source=source,simulations=diag.get("simulations",0),
                         evidence=diag.get("nonzero_returns",0),random=diag.get("random_exploration",False),
                         prior=diag.get("base_probabilities")))
        moves.append(action)
        observe(end)
    if trace.winner!=board.winner or trace.ply!=len(moves):
        raise ValueError("Independent game replay differs")
    return dict(samples=samples,identities=identities,moves=moves,winner=board.winner,learner_color=side,
                opponent=preferred,actual_opponent=rival,opening=asdict(start),action_seed=action_seed,
                search_seed=search_seed,decisions=rows)


def round_games(model, az_evaluator, fixed, history, streams, *, simulations, n_games, late, stop, progress):
    options=tuple(history)
    evaluators={"current":DDQNInference(model,"DDQN-P0"),"az":az_evaluator}
    raw={"frozen":DDQNInference(fixed,"DDQN-P0")}
    raw.update({name:DDQNInference(net,"DDQN-P0") for name,net in history.items()})
    evaluators.update({k:raw_group(v) for k,v in raw.items()})
    counts=[0,0]
    def observe(ended):
        counts[0]+=1
        counts[1]+=ended
    jobs=[]
    for _ in range(n_games):
        initial=opening(streams["opening"],late)
        opponent=str(streams["opponent"].choice(OPPONENTS,p=WEIGHTS))
        rival=(str(streams["opponent"].choice(options)) if options else "frozen") if opponent=="historical" else opponent
        side=int(streams["color"].choice((1,-1)))
        seeds=[int(streams[key].integers(2**63)) for key in ("action","search")]
        jobs.append(worker((initial,opponent,rival,side,*seeds),simulations=simulations,observe=observe))
    started=perf_counter()
    tick=started
    def pulse():
        nonlocal tick
        if stop():
            raise StopRound()
        now=perf_counter()
        if now-tick>=5:
            progress(counts[0],counts[1],now-started)
            tick=now
    pulse()
    rows=drive_requests(jobs,evaluators,batch_limit=20,pulse=pulse)
    elapsed=perf_counter()-started
    stats={k:asdict(v.stats) for k,v in {"current":evaluators["current"],"az":az_evaluator,**raw}.items()}
    return rows,stats,elapsed
