"""Run the two formal DDQN stages and the frozen evaluation with durable attempt logs."""
import argparse
from contextlib import redirect_stderr,redirect_stdout
from datetime import datetime
import json
import os
from pathlib import Path
from queue import Empty,Queue
import subprocess
import sys
from threading import Thread
import traceback

from .runtime import Stop,emit,lock


BUDGET=1_000_000
BASELINE_TRANSITIONS=333_652
MODULE=__package__


class Tee:
    def __init__(self,console,file):
        self.console,self.file=console,file

    def write(self,text):
        self.file.write(text)
        self.file.flush()
        try:
            self.console.write(text)
            self.console.flush()
        except OSError:
            pass  # The file remains useful when the console output pipe closes.
        return len(text)

    def flush(self):
        self.file.flush()


def event(attempt,kind,**fields):
    with (attempt/"events.jsonl").open("a",encoding="utf-8") as file:
        file.write(json.dumps(dict(time=datetime.now().astimezone().isoformat(),event=kind,**fields))+"\n")


def previous_interrupts(attempt):
    for previous in sorted(attempt.parent.iterdir(),reverse=True):
        if previous==attempt or not previous.is_dir():
            continue
        path=previous/"events.jsonl"
        if path.is_file() or (previous/"launcher.log").is_file():
            if not path.is_file() and (previous/"launcher_exit.json").is_file():
                break
            lines=path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
            events=[]
            for line in lines:
                try:
                    events.append(json.loads(line)["event"])
                except (ValueError,KeyError,TypeError):
                    break
            if "run_exit" not in events:
                emit(f"WARNING: previous attempt {previous.name} has no recorded exit. "
                     "A launcher or process was interrupted before it could report a status.")
                event(attempt,"missing_prior_exit",previous=previous.name)
            break


def invoke(attempt,label,arguments,stop):
    """Stream both worker pipes to separate logs and preserve the native exit status."""
    emit(f"=== {label} ===")
    if stop:
        return 130
    stop_file=attempt/"stop.request"
    args=[sys.executable,"-u","-X","faulthandler",*arguments,"--stop-file",str(stop_file)]
    process=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                             text=True,encoding="utf-8",errors="replace",
                             env=dict(os.environ,PYTHONIOENCODING="utf-8"))
    event(attempt,"worker_started",stage=label,pid=process.pid)
    queue=Queue()

    def drain(pipe,name):
        try:
            with pipe:
                for line in pipe:
                    queue.put((name,line))
        except OSError as exc:
            queue.put(("stderr",f"ERROR: could not read worker {name}: {exc}\n"))
        finally:
            queue.put((name,None))

    for pipe,name in ((process.stdout,"stdout"),(process.stderr,"stderr")):
        Thread(target=drain,args=(pipe,name),daemon=True).start()
    pipes=2
    sent=False
    while pipes or process.poll() is None:
        if stop and not sent:
            emit("Interrupt requested; waiting for the worker to stop safely.")
            stop_file.touch()
            sent=True
        try:
            name,line=queue.get(timeout=.2)
        except Empty:
            continue
        if line is None:
            pipes-=1
        else:
            out=sys.stdout if name=="stdout" else sys.stderr
            print(line,end="",file=out,flush=True)
    code=process.wait()
    event(attempt,"worker_exit",stage=label,pid=process.pid,exit_code=code)
    if code not in (0,130) and not (stop and (code&0xffffffff)==0xc000013a):
        print(f"ERROR: {label} worker exited with code {code} (0x{code&0xffffffff:08X}). "
              f"See {attempt/'stderr.log'}.",file=sys.stderr,flush=True)
        return code
    if stop or code==130:
        emit(f"{label} interrupted. Restart the same command to resume.")
        return 130
    emit(f"{label} worker exited successfully (0).")
    return 0


def run(root,baseline,attempt,device,stop):
    if baseline.parent==root or baseline.parent in root.parents or root in baseline.parents:
        raise ValueError("The output directory and baseline directory must be separate")
    previous_interrupts(attempt)
    for mode,label in (("original","Original Training"),("enhanced","Enhanced Training")):
        args=["-m",MODULE+".train",mode,"--output",str(root/mode),"--device",device,
              "--transitions",str(BUDGET)]
        if mode=="original":
            args+=["--resume",str(baseline),"--baseline-transitions",str(BASELINE_TRANSITIONS)]
        code=invoke(attempt,label,args,stop)
        if code:
            return code
    final=root/"evaluation"
    if final.exists():
        if not (final/"complete.json").is_file():
            raise FileExistsError(f"Evaluation destination already exists without complete.json: {final}")
        emit("=== Evaluation ===")
        emit(f"Evaluation already complete: {final}")
        return 0
    staging=root/f"evaluation_incomplete_{attempt.name}"
    code=invoke(attempt,"Evaluation",["-m",MODULE+".evaluate","--original",str(root/"original"),
                "--enhanced",str(root/"enhanced"),"--output",str(staging),"--device",device],stop)
    if code:
        return code
    if not (staging/"complete.json").is_file():
        raise RuntimeError(f"Evaluation exited without publishing complete.json: {staging}")
    staging.rename(final)
    emit(f"Formal workflow complete: {final}")
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--baseline",required=True,type=Path)
    parser.add_argument("--attempt",required=True,type=Path)
    parser.add_argument("--device",required=True)
    args=parser.parse_args()
    root,baseline,attempt=(value.resolve() for value in (args.output,args.baseline,args.attempt))
    if attempt.parent!=root/"attempts":
        parser.error("Attempt logs must be inside <output>/attempts")
    attempt.mkdir(parents=True,exist_ok=True)
    with ((attempt/"stdout.log").open("a",encoding="utf-8") as out,
          (attempt/"stderr.log").open("a",encoding="utf-8") as err,
          redirect_stdout(Tee(sys.stdout,out)),redirect_stderr(Tee(sys.stderr,err))):
        event(attempt,"run_started",pid=os.getpid(),device=args.device,output=str(root),
              baseline=str(baseline))
        emit(f"Attempt logs: {attempt}")
        code=1
        stop=Stop()
        try:
            global_lock=Path(__file__).resolve().parents[2]/"runs"/".phase3_formal.lock"
            global_lock.parent.mkdir(exist_ok=True)
            with stop.signals(),lock(global_lock):
                code=run(root,baseline,attempt,args.device,stop)
        except Exception:
            print("ERROR: formal workflow failed.",file=sys.stderr,flush=True)
            traceback.print_exc()
        finally:
            event(attempt,"run_exit",exit_code=code)
        return code if code in (0,130) else 1


if __name__=="__main__":
    raise SystemExit(main())
