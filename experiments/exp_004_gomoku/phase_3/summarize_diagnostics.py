"""Aggregate the DDQN diagnostic CSVs without running games or loading networks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(folder):
    games=pd.read_csv(folder/"games.csv")
    cases=pd.read_csv(folder/"tactical.csv")
    training=pd.read_csv(folder/"training.csv")
    assert len(games)==630 and len(cases)==280
    assert games.groupby(["episode","opponent","ddqn_role"]).size().eq(15).all()
    assert games.groupby(["episode","opponent","opening"]).size().eq(2).all()
    assert cases.groupby(["episode","task"]).size().eq(8).all()
    assert training.episode.tolist()==list(range(1,10001))
    assert training.length.sum()==training.transitions.iloc[-1]
    groups=games.assign(win=games.result.eq(1),draw=games.result.eq(0),loss=games.result.eq(-1))
    roles=pd.concat([groups,groups.assign(ddqn_role="Overall")])
    roles.groupby(["episode","opponent","ddqn_role"]).agg(
        games=("result","size"),wins=("win","sum"),draws=("draw","sum"),losses=("loss","sum"),
        mean_plies=("plies","mean")).to_csv(folder/"match_summary.csv")
    tasks=pd.concat([cases,cases.assign(task="Overall")])
    stats=tasks.groupby(["episode","task"]).agg(
        cases=("correct","size"),correct=("correct","sum"),greedy_accuracy=("greedy_accuracy","mean"),
        rank_median=("best_correct_rank","median"),rank_worst=("best_correct_rank","max"),
        correct_q_mean=("best_correct_q","mean"),max_q_mean=("max_legal_q","mean"),
        min_q=("q_min","min"),max_q=("max_legal_q","max"),q_mean=("q_mean","mean"),
        pooled_legal_count=("legal_count","sum"),below=("q_below_minus_one","sum"),above=("q_above_one","sum"))
    stats["outside_fraction"]=(stats.below+stats.above)/stats.pooled_legal_count
    stats.to_csv(folder/"tactical_summary.csv")
    cutoffs=[0,100,500,1000,2000,5000,10000]
    rows=[]
    for start,end in zip(cutoffs,cutoffs[1:]):
        part=training[training.episode.between(start+1,end)]
        last=part.iloc[-1]
        update_counts=training.updates.diff().fillna(training.updates).loc[part.index]
        valid=part.loss.notna()
        rows.append(dict(start=start+1,end=end,mean_plies=part.length.mean(),
                         median_plies=part.length.median(),
                         mean_update_loss=np.average(part.loss[valid],weights=update_counts[valid]) if valid.any() else None,
                         epsilon_next=last.epsilon_next,transitions=int(last.transitions),updates=int(last.updates)))
    pd.DataFrame(rows).to_csv(folder/"training_summary.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    summarize(parser.parse_args().folder)
