"""Render training and evaluation curves in a process without PyTorch."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

OPPONENTS=("Random","Tactical","Pattern Heuristic")

def curves(output,training,wdl):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig=Figure(figsize=(10,7),layout="constrained")
    FigureCanvasAgg(fig)
    ax=fig.subplots(2,2)
    bench=defaultdict(list)
    for row in wdl:
        if row["family"]!="empty" and row["opponent"] in OPPONENTS:
            bench[row["policy"]].append(row["expected_return"])
    for mode,rows in training.items():
        t=[r["transitions"] for r in rows]
        loss=[np.nan if r.get("loss") is None else r["loss"] for r in rows]
        # Plot a finite trailing mean of the logged per-game losses.
        smoothed=[]
        for i in range(len(loss)):
            window=[v for v in loss[max(i-99,0):i+1] if np.isfinite(v)]
            smoothed.append(np.mean(window) if window else np.nan)
        ax[0,0].plot(t,smoothed,label=mode)
        ax[0,1].plot(t,[r["wall_seconds"]/3600 for r in rows],label=mode)
        points=sorted((s["transitions"],s["wall_seconds"]/3600,np.mean(bench[s["policy"]]))
                      for s in rows if s.get("policy") in bench)
        if points:
            steps,hours,returns=zip(*points)
            ax[1,0].plot(steps,returns,"o-",label=mode)
            ax[1,1].plot(hours,returns,"o-",label=mode)
    for panel,(x,y) in zip(ax.flat,(("Transitions","Mean loss (100 games)"),
                                     ("Transitions","Training hours"),
                                     ("Transitions","Benchmark mean return"),
                                     ("Training hours","Benchmark mean return")),strict=True):
        panel.set(xlabel=x,ylabel=y)
        if panel.lines:
            panel.legend()
    fig.savefig(output/"learning_curves.png",dpi=140)



def matrices(output,names,rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig=Figure(figsize=(15,6),layout="constrained")
    FigureCanvasAgg(fig)
    for panel,family in zip(fig.subplots(1,3),("empty","concentrated","uniform"),strict=True):
        values=[[float(r[n]) if r[n]!="" else np.nan for n in names]
                for r in rows if r["family"]==family]
        im=panel.imshow(values,vmin=0,vmax=1,cmap="RdYlGn")
        panel.set(title=family,xticks=range(len(names)),yticks=range(len(names)),
                  xticklabels=names,yticklabels=names)
        panel.tick_params(axis="x",labelrotation=90,labelsize=7)
        panel.tick_params(axis="y",labelsize=7)
    fig.colorbar(im,ax=fig.axes,label="Row policy score (win=1, draw=0.5)")
    fig.savefig(output/"matrix.png",dpi=140)


if __name__=="__main__":
    first,second=json.load(sys.stdin)
    if sys.argv[1]=="--ratings":
        # Keep SciPy's BFGS and its OpenMP runtime out of the PyTorch process.
        from ...phase_6.evaluate import ratings

        elo=[]
        for family in ("empty","concentrated","uniform"):
            pool=[row for row in second if row["family"]==family and not row["duplicate"]]
            elo.extend(dict(family=family,policy=name,elo=value)
                       for name,value in ratings(first,pool).items())
        json.dump(elo,sys.stdout)
    elif sys.argv[1]=="--matrix":
        matrices(Path(sys.argv[2]),first,second)
    else:
        curves(Path(sys.argv[1]),first,second)
