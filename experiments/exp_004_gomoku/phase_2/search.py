"""Tactical policies, static evaluation and budgeted negamax."""
from dataclasses import dataclass
from time import perf_counter

from ..core.board import Board, neighbors
from ..core.policy import Decision
from .patterns import WEIGHTS, profile, summarize, winning_points

WIN = 1_000_000


@dataclass(frozen=True)
class Config:
    depth: int = 4
    nodes: int | None = 1000
    seconds: float | None = 1.
    radius: int = 2
    full: bool = False
    tt_size: int = 4096
    weights: tuple = tuple(WEIGHTS.items())
    cancelled: object = None  # optional threading.Event


@dataclass(frozen=True)
class Entry:
    cells: tuple
    player: int
    depth: int
    value: int
    bound: str
    best: int
    pv: tuple


class Interrupted(Exception):
    pass


def center_key(size,a):
    r,c=divmod(a,size)
    return abs(2*r-size+1)+abs(2*c-size+1),a


def ordered(board, config, legal, own, enemy):
    # Full search retains every legal move. Tactical reduction preempts radius.
    wins, blocks = winning_points(own), winning_points(enemy)
    if config.full:
        pool = legal
    elif wins or blocks:
        pool = wins or blocks
    else:
        occupied = [a for a,x in enumerate(board.cells) if x]
        near = {b for a in occupied for b in neighbors(board.size,config.radius)[a]}
        pool = tuple(a for a in legal if a in near) if occupied else (min(legal,key=lambda a:center_key(board.size,a)),)
        pool = pool or legal
    return sorted(pool,key=lambda a:(a not in wins,a not in blocks,*center_key(board.size,a)))


def profiles(board):
    return tuple(profile(board.cells,board.size,p) for p in (board.player,-board.player))


def estimate(own,enemy,weights):
    def score(threats):
        return sum(weights.get(k,0)*n for k,n in summarize(threats).items())
    return max(-WIN+1,min(WIN-1,score(own)-score(enemy)))


class Search:
    def __init__(self,config,evaluator=None,ordering=None,tactics=None,pattern_state=None):
        self.config=config
        self.weights=dict(config.weights)
        self.table={}
        self.nodes=self.leaves=self.cutoffs=self.tt_hits=0
        self.started=perf_counter()
        self.evaluator,self.ordering=evaluator,ordering
        self.tactics=tactics
        self.pattern_state=pattern_state
        self.expanded=self.exact_leaves=0

    def profiles(self,board):
        return profiles(board) if self.pattern_state is None else self.pattern_state.profiles(board.player)

    def check(self):
        cfg=self.config
        if ((cfg.cancelled is not None and cfg.cancelled.is_set())
                or (cfg.seconds is not None and perf_counter()-self.started>=cfg.seconds)):
            raise Interrupted

    def negamax(self,board,depth,alpha,beta):
        self.check()
        if self.config.nodes is not None and self.nodes>=self.config.nodes:
            raise Interrupted
        self.nodes+=1
        if board.winner is not None:
            self.leaves+=1
            return WIN*board.reward(board.player),()
        tactic=self.tactics(board) if self.tactics else None
        if tactic is not None and tactic.value is not None:
            self.leaves+=1
            self.exact_leaves+=1
            return int(WIN*tactic.value),tactic.actions[:1]
        if depth==0:
            self.leaves+=1
            if self.evaluator:
                return self.evaluator(board.snapshot()),()
            return estimate(*self.profiles(board),self.weights),()
        key=board.hash
        signature=tuple(board.cells)
        entry=self.table.get(key)
        if entry and (entry.cells!=signature or entry.player!=board.player):
            entry=None  # Verify the position before trusting a 64-bit key.
        if entry and entry.depth==depth:
            if (entry.bound=="EXACT" or (entry.bound=="LOWER" and entry.value>=beta)
                    or (entry.bound=="UPPER" and entry.value<=alpha)):
                self.tt_hits+=1
                return entry.value,entry.pv
        original=alpha
        self.expanded+=1
        moves=(sorted(tactic.actions,key=lambda a:center_key(board.size,a)) if tactic is not None else
               ordered(board,self.config,board.legal_actions(),*self.profiles(board)))
        if self.ordering and (tactic is None or len(moves)>1):
            moves=self.ordering(board.snapshot(),moves)
            if tactic is not None:
                self.check()
        if entry and entry.best in moves:
            moves.remove(entry.best)
            moves.insert(0,entry.best)
        best,pv=-WIN-1,()
        for action in moves:
            board.make(action)
            if self.pattern_state is not None:
                self.pattern_state.make(action,-board.player)
            try:
                value,line=self.negamax(board,depth-1,-beta,-alpha)
                value=-value
            finally:
                board.unmake()
                if self.pattern_state is not None:
                    self.pattern_state.unmake()
            if value>best:
                best,pv=value,(action,*line)
            alpha=max(alpha,best)
            if alpha>=beta:
                self.cutoffs+=1
                break
        bound="UPPER" if best<=original else "LOWER" if best>=beta else "EXACT"
        if self.config.tt_size>0:
            if key not in self.table and len(self.table)>=self.config.tt_size:
                del self.table[next(iter(self.table))]
            self.table[key]=Entry(signature,board.player,depth,best,bound,pv[0],pv)
        return best,pv


def alpha_beta(state,legal,config,rng,*,evaluator=None,ordering=None,tactics=None,pattern_factory=None):
    board=Board.from_snapshot(state)
    search=Search(config,evaluator,ordering,tactics,pattern_factory(board) if pattern_factory else None)
    if tactics is None:
        own,enemy=search.profiles(board)
        moves=ordered(board,config,legal,own,enemy)
        patterns=dict(patterns=summarize(own),opponent_patterns=summarize(enemy))
    else:
        root=tactics(board)
        if root.reason:
            action=int(rng.choice(root.actions))
            return Decision(action,dict(candidates=root.actions,root_reason=root.reason,exact_tactical_decision=True,
                            evaluation=None if root.value is None else int(WIN*root.value),nodes=0,leaves=0,
                            expanded=0,cutoffs=0,exact_leaves=0,completed_depth=0,fallback=False,pv=(action,),
                            seconds=perf_counter()-search.started))
        moves=sorted(root.actions,key=lambda a:center_key(board.size,a))
        patterns={}
    # Even with full search and zero budget the fallback sees all direct tactics.
    value,pv,depth=None,(moves[0],),0
    for d in range(1,config.depth+1):
        try:
            value,pv=search.negamax(board,d,-WIN-1,WIN+1)
            depth=d
            if value==WIN:
                break
        except Interrupted:
            break
    return Decision(pv[0],dict(candidates=moves,**patterns,expanded=search.expanded,exact_leaves=search.exact_leaves,
                    evaluation=value,completed_depth=depth,nodes=search.nodes,leaves=search.leaves,
                    cutoffs=search.cutoffs,tt_hits=search.tt_hits,tt_entries=len(search.table),
                    seconds=perf_counter()-search.started,pv=pv,fallback=depth==0))


def random_policy(state,legal,config,rng):
    return Decision(int(rng.choice(legal)))


def tactical(state,legal,config,rng):
    board=Board.from_snapshot(state)
    own,enemy=profiles(board)
    moves=ordered(board,config,legal,own,enemy)
    return Decision(moves[0],dict(candidates=moves,patterns=summarize(own),opponent_patterns=summarize(enemy)))


def heuristic(state,legal,config,rng):
    board=Board.from_snapshot(state)
    search=Search(config)
    own,enemy=profiles(board)
    moves=ordered(board,config,legal,own,enemy)
    value,choice=-WIN-1,moves[0]
    for a in moves:
        try:
            search.check()
        except Interrupted:
            break
        board.make(a)
        try:
            score=WIN*board.reward(state.player) if board.winner is not None else -estimate(*profiles(board),search.weights)
        finally:
            board.unmake()
        search.leaves+=1
        if score>value:
            value,choice=score,a
    return Decision(choice,dict(candidates=moves,patterns=summarize(own),evaluation=value if search.leaves else None,
                                leaves=search.leaves,seconds=perf_counter()-search.started,fallback=not search.leaves))


POLICIES = {"Human":None,"Random":random_policy,"Tactical":tactical,
            "Pattern Heuristic":heuristic,"Alpha-Beta":alpha_beta}
