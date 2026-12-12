"""Validated move logs and sample-only batch matches."""
import numpy as np

from ..core.board import Board
from ..phase_6.policies import decide


def replay(record):
    if record["schema"]!=1 or record["size"]!=15:
        raise ValueError("Unsupported game record")
    if type(record["seed"]) is not int or record["seed"]<0 or not isinstance(record["moves"],list):
        raise ValueError("Invalid seed or move list")
    board=Board(record["size"])
    for action in record["moves"]:
        board.make(action)
    return board


def choose(state, policy, config, seed, ply, game=0, **options):
    rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(game,ply,int(state.player==-1))))
    return decide(policy,state,config,rng,**options)


def batch(seats,config,seed,games,progress,**options):
    totals={"Black":0,"White":0,"Draw":0}
    for i in range(games):
        board=Board()
        while board.winner is None:
            if config.cancelled.is_set():
                return totals
            decision=choose(board.snapshot(),seats[board.player],config,seed,len(board.history),i,**options)
            if config.cancelled.is_set():
                return totals
            board.make(decision.action)
        totals[{1:"Black",-1:"White",0:"Draw"}[board.winner]]+=1
        progress.put((i+1,totals.copy()))
    return totals
