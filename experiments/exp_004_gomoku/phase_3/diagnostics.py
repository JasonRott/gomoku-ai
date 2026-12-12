"""Frozen DDQN-only evaluation. Outputs go to a fresh directory."""
import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
import torch

from ..core.board import Board
from ..core.symmetry import mappings
from ..learning.checkpoints import load_model
from ..learning.neural import device_for
from ..phase_2.search import Config, POLICIES
from ..phase_6.evaluate import opening, write
from .ddqn import policy

EPISODES=(0,100,500,1000,2000,5000,10000)
OPPONENTS=("Random","Tactical","Pattern Heuristic")
SIZE=15


@cache
def segments(length):
    result=[]
    for r in range(SIZE):
        for c in range(SIZE):
            for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
                if 0<=r+(length-1)*dr<SIZE and 0<=c+(length-1)*dc<SIZE:
                    result.append(tuple((r+i*dr)*SIZE+c+i*dc for i in range(length)))
    return result


def replay(moves):
    b=Board()
    for a in moves:
        b.make(a)
    if b.winner is not None:
        raise ValueError("Expected a legal nonterminal position")
    return b


def winning(cells,player):
    # Enumerate all five-cell segments independently of engine/heuristic detection.
    return {
        line[vals.index(0)] for line in segments(5)
        if (vals:=tuple(cells[i] for i in line)).count(player)==4 and vals.count(0)==1
    }


def correct_actions(board,task):
    cells=board.cells
    p=board.player
    if task=="win":
        return winning(cells,p)
    if task=="block":
        threats=winning(cells,-p)
        assert not winning(cells,p) and len(threats)==1
        return threats
    result=set()
    # Independent contiguous windows specify the local tactical objective.
    straight_four=(0,p,p,p,p,0)
    for a in board.legal_actions():
        after=cells.copy()
        after[a]=p
        if task=="broken_four":
            qualifies=any(a in line and (vals:=tuple(after[i] for i in line)).count(p)==4
                          and vals[0]==vals[-1]==p and vals.count(0)==1
                          for line in segments(5))
        elif task=="straight_four":
            qualifies=any(a in line[1:-1] and tuple(after[i] for i in line)==straight_four
                          for line in segments(6))
        else:
            # The new stone must contribute to a three with a legal extension to open four.
            qualifies=False
            for line in segments(6):
                if a not in line[1:-1] or after[line[0]] or after[line[-1]]:
                    continue
                inside=[after[i] for i in line[1:-1]]
                if inside.count(p)==3 and inside.count(0)==1:
                    qualifies=True
                    break
        if qualifies:
            result.add(a)
    return result


def fixtures():
    middle=7*15
    scattered=[2*15+2,2*15+10,4*15+4,4*15+12]
    recipes={"win":([middle+i for i in (0,1,2,3)],scattered),
             "block":(scattered,[middle+i for i in (0,1,2,3)]),
             "straight_four":([middle+i for i in (6,7,8)],scattered[:3]),
             "broken_four":([middle+i for i in (5,7,9)],scattered[:3]),
             "open_three":([middle+i for i in (6,7)],scattered[:2])}
    for task,(black,white) in recipes.items():
        moves=[a for pair in zip(black,white,strict=True) for a in pair]
        base=correct_actions(replay(moves),task)
        assert base
        for symmetry,g in enumerate(mappings(15)):
            changed=tuple(g[a] for a in moves)
            board=replay(changed)
            answers=correct_actions(board,task)
            assert answers=={g[a] for a in base}
            yield task,symmetry,board.snapshot(),answers,changed


def tactics(net,episode,seed):
    for task,symmetry,s,answers,moves in fixtures():
        rng=np.random.default_rng(np.random.SeedSequence(seed,spawn_key=(1,symmetry)))
        decision=policy(net,s,s.legal_actions(),rng)
        q=decision.diagnostics["q_values"]
        values=np.array(list(q.values()))
        maximum=float(values.max())
        best=max(q[a] for a in answers)
        greedy={a for a,v in q.items() if v==maximum}
        yield dict(episode=episode,task=task,symmetry=symmetry,moves=" ".join(map(str,moves)),
                   correct_actions=" ".join(map(str,sorted(answers))),chosen=decision.action,
                   correct=int(decision.action in answers),greedy_accuracy=len(greedy&answers)/len(greedy),
                   best_correct_rank=1+int(np.sum(values>best)),best_correct_q=best,max_legal_q=maximum,
                   correct_action_ranks=" ".join(f"{a}:{1+int(np.sum(values>q[a]))}" for a in sorted(answers)),
                   correct_action_q=" ".join(f"{a}:{q[a]:.9g}" for a in sorted(answers)),
                   legal_count=len(values),q_min=float(values.min()),q_p10=float(np.quantile(values,.1)),
                   q_median=float(np.median(values)),q_p90=float(np.quantile(values,.9)),
                   q_mean=float(values.mean()),q_std=float(values.std()),
                   q_below_minus_one=int(np.sum(values < -1)),q_above_one=int(np.sum(values>1)),
                   q_outside_fraction=float(np.mean(abs(values)>1)))


def games(net,episode,starts,seed):
    config=Config(seconds=None)  # Fixed work and seeds, no clock-dependent heuristic cutoff.
    for i,name in enumerate(OPPONENTS):
        for j,moves in enumerate(starts):
            for role in (1,-1):
                board=replay(moves)
                rngs=[np.random.default_rng(x) for x in np.random.SeedSequence(
                    seed,spawn_key=(2,i,j,int(role==-1))).spawn(2)]
                while board.winner is None:
                    state=board.snapshot()
                    legal=state.legal_actions()
                    if state.player==role:
                        a=policy(net,state,legal,rngs[0]).action
                    else:
                        a=POLICIES[name](state,legal,config,rngs[1]).action
                    board.make(a)
                yield dict(episode=episode,opponent=name,opening=j,ddqn_role="Black" if role==1 else "White",
                           result=board.reward(role),plies=len(board.history))


def training_rows(path,epsilon_steps):
    previous=0
    for line in path.read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        total=row["transitions"]
        yield dict(episode=row["games"],length=total-previous,loss=row["loss"],
                   epsilon_next=max(.05,1-.95*total/epsilon_steps),
                   transitions=total,updates=row["updates"])
        previous=total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",default="auto")
    parser.add_argument("--seed",type=int,default=4306)
    args=parser.parse_args()
    torch.set_num_threads(2)
    device=device_for(args.device)
    list(fixtures())
    args.output.mkdir(parents=True,exist_ok=False)
    starts=[tuple(a for a,_,_ in opening(np.random.default_rng(np.random.SeedSequence(
        args.seed,spawn_key=(0,i))),False).history) for i in range(15)]
    all_games,tactical,config=[],[],{}
    for n in EPISODES:
        path=args.source/f"game_{n}.model.pt"
        net,metadata=load_model(path,"ddqn",device)
        assert metadata["stats"]["games"]==n
        config[n]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metadata=metadata)
        tactical.extend(tactics(net,n,args.seed))
        all_games.extend(games(net,n,starts,args.seed))
        write(args.output/"games.csv",all_games)
        write(args.output/"tactical.csv",tactical)
        print(f"game_{n}: {len(all_games)} games accumulated",flush=True)
    write(args.output/"training.csv",list(training_rows(args.source/"training.jsonl",
        config[10000]["metadata"]["config"]["epsilon_steps"])))
    (args.output/"config.json").write_text(json.dumps(dict(seed=args.seed,device=str(device),torch=str(torch.__version__),
        openings=starts,checkpoints=config),indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
