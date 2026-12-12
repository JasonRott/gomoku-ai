"""Create the Enhanced AlphaZero research archive without importing PyTorch."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

from ...phase_4a.pilot import write_csv
from ..formal_audit import read_jsonl
from ..formal_report import grouped, read_csv, save_plot, wdl_rows
from .experiment import RESULTS, TARGET_COLUMNS


def copy_compressed(source, target):
    with source.open("rb") as stream, target.open("wb") as output, gzip.GzipFile(
            fileobj=output, mode="wb", filename="", mtime=0) as compressed:
        shutil.copyfileobj(stream, compressed)


def manifest(run, expert):
    rows = {}
    for directory, names in ((run, [*run.glob("transition_*.json"), *run.glob("recovery_[01].json"),
                                    run/"latest.json"]),
                             (expert, [expert/"random_init.json", expert/"pretrained.json"])):
        for path in names:
            doc = json.loads(path.read_text(encoding="utf-8"))
            for name, digest in doc["sha256"].items():
                with (directory/name).open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != digest:
                        raise ValueError(f"Checkpoint hash differs: {name}")
            rows[path.stem] = doc
    committed = sorted(doc["metadata"]["stats"]["games"] for name, doc in rows.items() if name.startswith("transition_"))
    if committed != list(range(0,4001,20)):
        raise ValueError("Missing formal milestones")
    return rows


def accuracy(fixed):
    for (checkpoint, mode, budget, kind), group in grouped(fixed, ("checkpoint","mode","budget","kind")):
        label = [int(r["correct"]) for r in group if r["correct"] != ""]
        cost = [float(r["seconds"]) for r in group if r["seconds"]]
        yield dict(checkpoint=checkpoint, mode=mode, budget=int(budget), kind=kind, n=len(group), correct=sum(label),
                   accuracy=mean(label) if label else None, exact=sum(bool(r["root_tactic"]) for r in group),
                   completed_simulations=sum(int(r["simulations"]) for r in group),
                   median_candidates=median(int(r["candidates"]) for r in group),
                   median_seconds=median(cost) if cost else None)


def value_summary(value):
    groups = defaultdict(list)
    for row in value:
        for side, phase in (("all","all"), (row["side"],"all"), ("all",row["phase"]), (row["side"],row["phase"])):
            groups[row["checkpoint"],row["source"],side,phase].append(row)
    for (checkpoint,source,side,phase), rows in groups.items():
        yield dict(checkpoint=checkpoint,source=source,side=side,phase=phase,n=len(rows),
                   mse=mean(float(r["squared_error"]) for r in rows),
                   bias=mean(float(r["residual"]) for r in rows),
                   prediction=mean(float(r["value"]) for r in rows), target=mean(int(r["target"]) for r in rows))


def training_by_family(games):
    def end(game):
        return next(n for n in (1000,1200,2400,3000,4000) if game["game_index"] <= n)
    groups = defaultdict(list)
    for g in games:
        groups[end(g),g["stage"],g["opening"]["family"]].append(g)
    for (end_game,stage,family), group in groups.items():
        count = Counter(g["winner"] for g in group)
        sources = Counter(row[0] for g in group for row in g["targets"])
        yield dict(through_games=end_game,stage=stage,family=family,games=len(group),black=count[1],
                   draw=count[0],white=count[-1],positions=sum(g["positions"] for g in group),
                   mean_plies=mean(len(g["moves"]) for g in group),target_sources=dict(sources),
                   simulations=sum(g["simulations"] for g in group),unique=len({tuple(g["moves"]) for g in group}))


def run_logs(run, output, prefix="training"):
    attempts = sorted(run.glob("attempts/*-launcher"))
    for title, sources in (("stdout", sorted(run.glob("attempts/*/stdout.log"))),
                           ("stderr", sorted(run.glob("attempts/*/stderr.log"))),
                           ("launcher", [p/"launcher.log" for p in attempts])):
        content = "".join(p.read_text(encoding="utf-8") for p in sources if p.exists())
        content = content.replace(str(Path.cwd())+"\\", "")
        (output/f"{prefix}_{title}.txt").write_text(content, encoding="utf-8")
    return [json.loads((p/"launcher_exit.json").read_text(encoding="utf-8")) if (p/"launcher_exit.json").exists()
            else dict(exit_record_missing=True,attempt=p.name) for p in attempts]


def plots(rounds, fixed, values, wdl, output):
    x = [r["games"] for r in rounds]
    fig, ax = plt.subplots(2,3,figsize=(11.5,6),layout="constrained")
    for axis,key,title in ((ax[0,0],"policy_loss","Policy CE"),(ax[0,1],"value_loss","Value MSE"),
                           (ax[0,2],"updates","Gradient updates"),(ax[1,0],"mean_noise_tv","Root noise · mean TV"),
                           (ax[1,1],"mean_candidates","Search · mean root candidates"),
                           (ax[1,2],"mean_root_coverage","Search · mean root coverage")):
        axis.plot(x,[r[key] for r in rounds])
        axis.set(xlabel="Games",title=title)
    save_plot(fig,output,"learning_curves.png")
    fig, ax = plt.subplots(2,3,figsize=(11.5,6),layout="constrained")
    for axis,key,title in ((ax[0,0],"beta_min","Pattern mix β"),(ax[0,1],"mean_guidance_tv","Prior shift · mean TV"),
                           (ax[0,2],"simulations","Cumulative simulations"),(ax[1,0],"evictions","FIFO evictions"),
                           (ax[1,1],"positions_per_s","Self-play positions/s"),(ax[1,2],"internal_exact","Internal exact leaf returns")):
        axis.plot(x,[r[key] for r in rounds])
        axis.set(xlabel="Games",title=title)
    save_plot(fig,output,"training_diagnostics.png")
    fig, ax = plt.subplots(1,3,figsize=(11.5,3.8),layout="constrained")
    def checkpoint_x(row):
        return -250 if row["checkpoint"] == "init" else int(row["checkpoint"])

    for axis,kind in zip(ax[:2],("win","block"),strict=True):
        for mode,style,marker in (("enhanced","-","o"),("pure","--","s"),("raw",":","x")):
            vals = [r for r in fixed if r["mode"]==mode and r["kind"]==kind and r["budget"] in (0,128)]
            axis.plot([checkpoint_x(r) for r in vals],[r["accuracy"] for r in vals],
                      linestyle=style,marker=marker,markersize=4,label=mode.title())
        axis.set(title="Immediate win" if kind=="win" else "Necessary defense",ylim=(-.04,1.04))
    ax[0].legend(fontsize=8)
    for source in ("exact_tactical","frozen_outcome"):
        vals = [r for r in values if (r["checkpoint"].isdigit() or r["checkpoint"]=="init")
                and r["source"]==source and r["phase"]==r["side"]=="all"]
        ax[2].plot([checkpoint_x(r) for r in vals],[r["mse"] for r in vals],label=source.replace("_"," "),marker="o")
    ax[2].set(title="Held-out Value MSE")
    ax[2].legend(fontsize=8)
    for axis in ax:
        axis.set_xticks([-250,0,1000,2400,4000],["Init","Expert","1,000","2,400","4,000"],fontsize=8)
        axis.set_xlabel("Self-play games")
    save_plot(fig,output,"fixed_evaluation.png")
    fig, axis = plt.subplots(figsize=(8,4.4),layout="constrained")
    curves = defaultdict(list)
    short = {"C2 Tactical-filtered MCTS":"C2","O-1000":"Original 1,000","O-4000":"Original 4,000"}
    for opponent in dict.fromkeys(r["opponent"] for r in wdl if r["lane"]=="sim" and r["subject"].startswith("E-")):
        group = [r for r in wdl if r["lane"]=="sim" and r["opponent"]==opponent and r["subject"].startswith("E-")]
        curve = tuple((int(r["checkpoint"]),r["score"]) for r in group)
        curves[curve].append(short.get(opponent,opponent))
    for curve, opponents in curves.items():
        label = ", ".join(opponents[:3])+"\n"+", ".join(opponents[3:]) if len(opponents)>3 else ", ".join(opponents)
        axis.plot(*zip(*curve),marker="o",label=label)
    axis.set(xlabel="Games",ylabel="Wins + half draws (fraction)",ylim=(-.04,1.04),title="Paired games · simulation budget")
    axis.legend(fontsize=8,ncols=2)
    save_plot(fig,output,"paired_progress.png")


def report(run, expert, pilot, evaluation, output):
    output.mkdir(parents=True,exist_ok=True)
    rounds, games = read_jsonl(run/"training.jsonl"), read_jsonl(run/"games.jsonl")
    audit = json.loads((run/"audit.json").read_text(encoding="utf-8"))
    if len(games) != 4000 or len(rounds) != 200 or audit["games"] != 4000:
        raise ValueError("Formal training and independent audit must be complete")
    ckpt = manifest(run,expert)
    (output/"checkpoint_manifest.json").write_text(json.dumps(ckpt,indent=2)+"\n",encoding="utf-8")
    copy_compressed(run/"games.jsonl",output/"selfplay_games.jsonl.gz")
    copy_compressed(pilot/"games.jsonl",output/"pilot_games.jsonl.gz")
    copy_compressed(expert/"expert_positions.jsonl",output/"expert_positions.jsonl.gz")
    dataset_sha = {}
    for name in ("dataset.npz","expert_positions.jsonl"):
        with (expert/name).open("rb") as stream:
            dataset_sha[name] = file_digest(stream,"sha256").hexdigest()
    for source,target in ((run/"training.jsonl","training.jsonl"),(run/"audit.json","selfplay_audit.json"),
                          (pilot/"training.jsonl","pilot_training.jsonl"),(pilot/"audit.json","pilot_audit.json"),
                          (expert/"expert_config.json","expert_config.json")):
        shutil.copyfile(source,output/target)
    for name in ("evaluation_config.json","evaluation.log","fixed.csv","value.csv","games.csv","decisions.csv",
                 "original_fixed.csv","original_holdout_games.csv"):
        shutil.copyfile(evaluation/name,output/name)
    fixed = list(accuracy(read_csv(output/"fixed.csv")))
    values = read_csv(output/"value.csv")
    original = read_csv(RESULTS/"formal_4000"/"value.csv")
    values += [dict(row,checkpoint="O-"+row["checkpoint"]) for row in original if row["checkpoint"] in ("1000","4000")]
    value = list(value_summary(values))
    paired = read_csv(output/"games.csv")
    if len(paired) != 200:
        raise ValueError("Missing paired evaluation games")
    wdl = list(wdl_rows(paired, False))
    by_opening = list(wdl_rows(paired, True))
    for name, rows in (("tactical_accuracy",fixed),("value_summary",value),("wdl",wdl),("wdl_by_opening",by_opening),
                       ("training_by_family",list(training_by_family(games)))):
        write_csv(output/f"{name}.csv",rows)
    decisions = read_csv(output/"decisions.csv")
    write_csv(output/"decision_efficiency.csv", [
        dict(lane=lane,policy=policy,decisions=len(group),seconds=sum(float(r["seconds"]) for r in group),
             median_seconds=median(float(r["seconds"]) for r in group),
             simulations=sum(int(r["simulations"]) for r in group),exact=sum(r["exact"]=="True" for r in group),
             fallback=sum(r["fallback"]=="True" for r in group))
        for (lane,policy), group in grouped(decisions,("lane","policy"))
    ])
    clocks = {}
    for file in ("expert_exit.json","evaluation_exit.json","resume_probe_exit.json"):
        path = run.parent/file
        if path.exists():
            clocks[file.removesuffix(".json")] = json.loads(path.read_text(encoding="utf-8-sig"))
    for stream in ("stdout","stderr"):
        path = run.parent/f"expert_{stream}.log"
        if path.exists():
            (output/f"expert_{stream}.txt").write_text(
                path.read_text(encoding="utf-8-sig").replace(str(Path.cwd())+"\\",""),encoding="utf-8")
    clocks.update(formal=run_logs(run,output),pilot=run_logs(pilot,output,"pilot"))
    (output/"run_config.json").write_text(json.dumps(dict(clocks=clocks,target_columns=TARGET_COLUMNS,expert_dataset_sha256=dataset_sha,
                                             training=ckpt["latest"]["metadata"]["config"]),indent=2)+"\n",encoding="utf-8")
    expert_rows = read_jsonl(expert/"expert_positions.jsonl")
    for row in expert_rows:
        row["phase"] = "early" if row["plies"] < 20 else "middle" if row["plies"] < 50 else "late"
    write_csv(output/"expert_distribution.csv", [
        dict(split=split, teacher=teacher, source=source, side=side, phase=phase, n=len(group),
             mean_entropy=mean(r["entropy"] for r in group), mean_top_mass=mean(r["top_mass"] for r in group))
        for (split,teacher,source,side,phase), group in grouped(expert_rows,("split","teacher","source","side","phase"))
    ])
    plots(rounds,fixed,value,wdl,output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run","expert","pilot","evaluation","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args = parser.parse_args()
    report(args.run,args.expert,args.pilot,args.evaluation,args.output)


if __name__ == "__main__":
    main()
