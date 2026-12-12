"""Immutable samples and consistently mapped D4 minibatches."""
from dataclasses import dataclass
from functools import cache

import numpy as np

from ..core.symmetry import inverse, mappings


@dataclass(frozen=True)
class Transition:
    board: bytes  # packed int8 relative board
    action: int
    reward: int
    next_board: bytes
    done: bool


@dataclass(frozen=True)
class Position:
    board: bytes
    policy: bytes  # packed float32 visit distribution
    outcome: int


class Replay:
    def __init__(self, capacity):
        self.capacity=capacity
        self.items=[]
        self.cursor=0

    def add(self,item):
        if len(self.items)<self.capacity:
            self.items.append(item)
        else:
            self.items[self.cursor]=item
        self.cursor=(self.cursor+1)%self.capacity

    def batch(self,n,rng):
        return [augment(self.items[i],int(rng.integers(8))) for i in
                rng.choice(len(self.items),n,replace=False)]


def encode(state):
    own,other=state.encode()[0].astype(np.int8)
    return (own-other).tobytes()


@cache
def permutation(size,sym):
    g=mappings(size)[sym]
    return g,np.array(inverse(g))


def augment(sample,sym):
    size=int(len(sample.board)**.5)
    g,rev=permutation(size,sym)
    board=np.frombuffer(sample.board,np.int8)[rev].tobytes()
    if isinstance(sample,Transition):
        nxt=np.frombuffer(sample.next_board,np.int8)[rev].tobytes()
        return Transition(board,g[sample.action],sample.reward,nxt,sample.done)
    pi=np.frombuffer(sample.policy,np.float32)[rev].tobytes()
    return Position(board,pi,sample.outcome)
