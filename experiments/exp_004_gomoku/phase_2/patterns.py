"""Group local threats by their stones and actual continuation points."""
from dataclasses import dataclass
from functools import lru_cache, cache

from ..core.board import DIRECTIONS


@cache
def lines(size):
    result = []
    for dr,dc in DIRECTIONS:
        for r in range(size):
            for c in range(size):
                if 0 <= r-dr < size and 0 <= c-dc < size:
                    continue
                line = []
                row,col = r,c
                while 0 <= row < size and 0 <= col < size:
                    line.append(row*size+col)
                    row,col = row+dr,col+dc
                if len(line)>=5:
                    result.append(tuple(line))
    return tuple(result)


@dataclass(frozen=True)
class Threat:
    kind: str
    stones: tuple[int, ...]
    points: frozenset[int]
    defense: frozenset[int]


@lru_cache(maxsize=32768)
def analyze_line(line):
    """Line already relative to the side being evaluated."""
    fours, threes = {}, {}
    threats = []
    for i in range(len(line)-4):
        window = line[i:i+5]
        if window==(1,)*5 and (i==0 or line[i-1]!=1):
            end=i+5
            while end<len(line) and line[end]==1:
                end+=1
            threats.append(Threat("five",tuple(range(i,end)),frozenset(),frozenset()))
        if window.count(1)==4 and window.count(0)==1:
            stones = tuple(i+k for k,x in enumerate(window) if x==1)
            fours.setdefault(stones,set()).add(i+window.index(0))
    counted=set()
    for stones, points in sorted(fours.items(),key=lambda item:-len(item[1])):
        if points <= counted:
            continue
        counted.update(points)
        left,right = stones[0]-1,stones[-1]+1
        open_ends = left>=0 and line[left]==0 and right<len(line) and line[right]==0
        if len(points)>1:
            kind = "open_four"
        elif stones[-1]-stones[0]==4:
            kind = "broken_four_open" if open_ends else "broken_four_closed"
        else:
            kind = "closed_four"
        threats.append(Threat(kind,stones,frozenset(points),frozenset(points)))
    for i in range(len(line)-5):
        if line[i] or line[i+5]:
            continue
        inside=line[i+1:i+5]
        if inside.count(1)==3 and inside.count(0)==1:
            stones=tuple(i+1+k for k,x in enumerate(inside) if x==1)
            extend=i+1+inside.index(0)
            # Filling the gap leaves both adjacent endpoints as distinct winning points.
            threes.setdefault(stones,{})[extend]={i,i+5,extend}
    for stones, options in threes.items():
        kind="straight_three" if stones[-1]-stones[0]==2 else "broken_three"
        defense=frozenset.intersection(*(frozenset(v) for v in options.values()))
        threats.append(Threat(kind,stones,frozenset(options),defense))
    for i in range(len(line)-3):
        if line[i:i+4]==(0,1,1,0):
            threats.append(Threat("open_two",(i+1,i+2),frozenset((i,i+3)),frozenset((i,i+3))))
    return tuple(threats)


def profile(cells,size,player):
    threats=[]
    for axis in lines(size):
        for t in analyze_line(tuple(cells[a]*player for a in axis)):
            threats.append(Threat(t.kind,tuple(axis[i] for i in t.stones),
                                  frozenset(axis[i] for i in t.points),
                                  frozenset(axis[i] for i in t.defense)))
    return threats


FOURS = ("open_four","closed_four","broken_four_open","broken_four_closed")
THREES = ("straight_three","broken_three")
WEIGHTS = dict(five=100000,open_four=9000,closed_four=650,broken_four_open=650,
               broken_four_closed=650,straight_three=120,broken_three=100,open_two=12,
               double_three=250,four_three=950,double_four=3500)


def summarize(threats):
    counts={}
    for t in threats:
        counts[t.kind]=counts.get(t.kind,0)+1
    fours=[t for t in threats if t.kind in FOURS]
    threes=[t for t in threats if t.kind in THREES]
    counts.update(compound_counts(fours, threes))
    return counts


def compound_counts(fours, threes):
    counts = {}
    for name, first, second in (("double_three",threes,threes),("four_three",fours,threes),
                                ("double_four",fours,fours)):
        if any(a.stones!=b.stones and not a.defense & b.defense
               for a in first for b in second):
            counts[name]=1
    return counts


def winning_points(threats):
    return {a for t in threats if t.kind in FOURS for a in t.points}
