"""Sampling policies used only in Enhanced DDQN training."""
from collections import deque
from functools import lru_cache

import numpy as np

from ...core.board import Board
from ...phase_2.patterns import winning_points
from ...phase_2.search import Config, WIN, alpha_beta, estimate, ordered, profiles


POOL=("Random","Tactical","Pattern","Alpha-Beta","Historical","Current")
MIX={
    "A":(.10,.25,.50,.10,0,.05),
    "B":(.05,.20,.40,.10,.05,.20),
    "C":(.05,.10,.15,.05,.15,.50),
}


def stage(transitions):
    return "A" if transitions<100000 else "B" if transitions<300000 else "C"


def probabilities(transitions, history, curriculum=True, opponents=True):
    weights=np.asarray(MIX[stage(transitions) if curriculum else "A"]).copy()
    if not opponents:
        return np.array([0.,0.,0.,0.,0.,1.])
    if not history:
        weights[-1]+=weights[-2]
        weights[-2]=0.
    return weights


def schedules(transitions, guided=True):
    return max(.05,1-.95*transitions/500000), max(0.,.75-.75*transitions/600000) if guided else 0.


def source(epsilon,rho,rng):
    value=rng.random()
    if value>=epsilon:
        return "Greedy"
    return "Guided" if value<epsilon*rho else "Random"


def softmax(scores,temperature):
    if not np.isfinite(temperature) or temperature<=0:
        raise ValueError("Temperature must be positive and finite")
    scores=np.asarray(scores,dtype=float)
    weights=np.exp((scores-scores.max())/temperature)
    return weights/weights.sum()


def tactical_moves(own,enemy):
    # If several opponent wins cannot all be blocked, still occupy one winning point.
    return sorted(winning_points(own) or winning_points(enemy))


@lru_cache(maxsize=8)
def settings(nodes):
    return Config(depth=4,nodes=nodes,seconds=None)


def classical(name,state,rng,temperature,nodes=200):
    legal=state.legal_actions()
    if name=="Random":
        return int(rng.choice(legal))
    board=Board.from_snapshot(state)
    own,enemy=profiles(board)
    forced=tactical_moves(own,enemy)
    if forced:
        return int(rng.choice(forced))
    config=settings(nodes)
    if name=="Alpha-Beta" and rng.random()<.9:
        return alpha_beta(state,legal,config,rng).action
    candidates=ordered(board,config,legal,own,enemy)
    if name=="Tactical":
        return int(rng.choice(candidates[:5]))
    weights=dict(config.weights)
    scores=[]
    for action in candidates:
        board.make(action)
        try:
            score=(WIN*board.reward(state.player) if board.winner is not None
                   else -estimate(*profiles(board),weights))
            scores.append(score)
        finally:
            board.unmake()
    return int(rng.choice(candidates,p=softmax(scores,temperature)))


class History:
    def __init__(self):
        self.snapshots=deque(maxlen=6)

    def capture(self,transitions,model):
        if transitions and transitions%50000==0:
            self.snapshots.append((transitions,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}))
