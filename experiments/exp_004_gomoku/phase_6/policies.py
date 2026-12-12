"""Adapters shared by the benchmark and the desktop demo."""
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter

from ..phase_2.search import POLICIES, WIN, alpha_beta
from ..phase_4.mcts import search
from ..phase_4a.variants import RADIUS_UCT_NAME, decide_variant
from ..phase_4b.variants import PATTERN, TACTICAL, decide_rollout
from ..phase_4c.variants import DEMO_NAME, decide_variant as decide_filtered

NAMES=(*POLICIES,"DDQN","UCT MCTS","Neural Policy","Neural Alpha-Beta","AlphaZero-style")
DEMO_NAMES=(*NAMES,RADIUS_UCT_NAME,TACTICAL,PATTERN,DEMO_NAME,"Enhanced PUCT")


@lru_cache(maxsize=4)
def cached_model(path,mtime,device,kind):
    from ..learning.checkpoints import load_model
    from ..learning.neural import device_for
    return load_model(path,kind,device_for(device))


def model(path,device,kind):
    if not path:
        raise ValueError(f"Select a compatible {kind} checkpoint")
    path=Path(path).resolve()
    try:
        return cached_model(path,path.stat().st_mtime_ns,device,kind)
    except (OSError,KeyError,RuntimeError,ImportError,UnpicklingError,EOFError,TypeError) as exc:
        raise ValueError(f"Cannot load {kind} checkpoint: {exc}") from exc


def neural_alpha_beta(net,state,legal,config,rng):
    from ..phase_5.az import predict
    inference=0.
    calls=0
    cache={}
    def infer(s):
        nonlocal inference,calls
        if s not in cache:
            start=perf_counter()
            actions=s.legal_actions()
            priors,value=predict(net,s,actions)
            inference+=perf_counter()-start
            calls+=1
            cache[s]=dict(zip(actions,map(float,priors))),value
        return cache[s]
    result=alpha_beta(state,legal,config,rng,evaluator=lambda s:int((WIN-1)*infer(s)[1]),
                      ordering=lambda s,moves:sorted(moves,key=lambda a:-infer(s)[0][a]))
    result.diagnostics.update(inference_seconds=inference,inference_calls=calls)
    return result


def decide(name,state,config,rng,simulations=64,device="auto",ddqn_path=None,az_path=None):
    legal=state.legal_actions()
    if name in POLICIES and POLICIES[name] is not None:
        return POLICIES[name](state,legal,config,rng)
    options=dict(simulations=simulations,seconds=config.seconds,cancelled=config.cancelled)
    if name=="UCT MCTS":
        return search(state,rng,**options)
    if name==RADIUS_UCT_NAME:
        return decide_variant("C",state,rng,**options)
    if name in (TACTICAL,PATTERN):
        return decide_rollout(name,state,rng,**options)
    if name==DEMO_NAME:
        return decide_filtered("C2",state,rng,**options)
    if name=="DDQN":
        net,_=model(ddqn_path,device,"ddqn")
        from ..phase_3.ddqn import policy
        return policy(net,state,legal,rng)
    if name in ("Neural Policy","Neural Alpha-Beta","AlphaZero-style","Enhanced PUCT"):
        net,_=model(az_path,device,"az")
        from ..phase_5 import az
        if name=="Neural Policy":
            return az.policy(net,state,legal,rng)
        if name=="Neural Alpha-Beta":
            return neural_alpha_beta(net,state,legal,config,rng)
        if name=="Enhanced PUCT":
            options["enhanced"] = True
        return az.puct(net,state,rng,**options)
    raise ValueError(f"Unsupported automated policy: {name}")
