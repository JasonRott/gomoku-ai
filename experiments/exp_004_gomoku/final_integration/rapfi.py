"""Run a verified Rapfi release through its published Gomocup text protocol."""

import argparse
from hashlib import file_digest
import logging
from pathlib import Path
from queue import Queue, Empty
import re
import sqlite3
import subprocess
from threading import Thread
from time import monotonic

from ..core.policy import Decision
from ..phase_3.enhanced.runtime import lock
from ..phase_4a.pilot import run_units
from ..phase_5.curriculum import reconstruct
from ..phase_7b.experiment import read, write
from .registry import Budget, decide
from .tournament import continue_game, export

RELEASE = "250615"
ASSET = "https://github.com/dotb1ue/rapfi/releases/download/250615/Rapfi-engine.7z"
EXPECTED = {
    "Rapfi-engine.7z":"1a3e24024062a153ac079060ee9589a37c6bdd1ecc54fed3908793c519594e05",
    "pbrain-rapfi-windows-avx2.exe":"1e02497433fb765626f954c895b0b92e057ac12a76c76318abe74d4050914e8e",
    "config.toml":"32b9180c91247541d399ceef62906d5ffeb48e34eb5f261612987633820d5d3c",
    "model210901.bin":"2fa08cb15cf240d9533548c3e011b03d46809f6858362e97ee873d0632aa2015",
    "mix9svqfreestyle_bsmix.bin.lz4":"6bc0d1b0ff8e1d857f7f412923cd458f38f1a435087c91ae71fec3676c23ef62",
}
ENGINE = "pbrain-rapfi-windows-avx2.exe"
MOVE = re.compile(r"(\d{1,2}),(\d{1,2})")


def provenance(directory):
    for name, expected in EXPECTED.items():
        with (directory/name).open("rb") as stream:
            if file_digest(stream,"sha256").hexdigest()!=expected:
                raise ValueError(f"Unverified release file {name}")
    return dict(release=RELEASE,asset=ASSET,sha256=EXPECTED,threads=1,depth_guard=99,
                hash_memory_bytes=33554432,rule=0,board_size=15)


class Rapfi:
    def __init__(self, directory):
        self.process = subprocess.Popen([str(directory.resolve()/ENGINE)],cwd=directory,
                                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                        text=True,encoding="utf-8",errors="replace",
                                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        self.lines = Queue()
        self.reader = Thread(target=self._read,daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.strip())
        self.lines.put(None)

    def send(self, commands):
        self.process.stdin.write("\n".join(commands)+"\n")
        self.process.stdin.flush()

    def receive(self, accept, seconds):
        end = monotonic()+seconds
        diagnostics = []
        cancel = getattr(self, "cancelled", None)
        while monotonic()<end:
            if cancel is not None and cancel.is_set():
                raise InterruptedError("Rapfi cancelled")
            try:
                remaining = max(0.,end-monotonic())
                line=self.lines.get(timeout=min(.05,remaining) if cancel is not None else remaining)
            except Empty:
                continue
            if line is None or line.startswith(("ERROR","UNKNOWN")):
                raise RuntimeError(f"Rapfi protocol failure: {line}")
            if accept(line):
                return line, diagnostics
            diagnostics.append(line)
        raise TimeoutError(f"Rapfi response deadline. Last messages: {diagnostics[-3:]}")

    def __enter__(self):
        try:
            self.send(["ABOUT"])
            self.identity=self.receive(lambda v:"name=" in v and "version=" in v,5)[0]
            if "0.43.01" not in self.identity and "0.43.1" not in self.identity:
                raise ValueError(f"Unexpected engine version: {self.identity}")
            self.send(["START 15"])
            self.receive(lambda v:v=="OK",5)
            self.send(["INFO rule 0","INFO max_memory 33554432","INFO timeout_match 0"])
        except BaseException:
            self.__exit__(None,None,None)
            raise
        return self

    def __exit__(self,*_):
        if self.process.poll() is None:
            try:
                self.send(["END"])
                self.process.wait(timeout=2)
            except (TimeoutError,subprocess.TimeoutExpired,OSError):
                self.process.kill()
                self.process.wait(timeout=2)
        self.process.stdin.close()
        self.reader.join(timeout=2)
        self.process.stdout.close()

    def choose(self,state,seconds):
        milliseconds=round(seconds*1000)
        settings=[f"INFO timeout_turn {milliseconds}","INFO time_left 3600000"]
        pieces=[f"{a%15},{a//15},{1 if p==state.player else 2}" for a,p in enumerate(state.cells) if p]
        self.send([*settings,"BOARD",*pieces,"DONE"] if pieces else [*settings,"BEGIN"])
        line,details=self.receive(MOVE.fullmatch,seconds+1)
        x,y=map(int,line.split(","))
        action=y*15+x
        if not 0<=x<15 or not 0<=y<15 or action not in state.legal_actions():
            raise ValueError(f"Rapfi returned illegal action {line}")
        return Decision(action,dict(engine_diagnostics=details[-15:]))


def smoke(directory):
    cases={
        "empty":([],None),
        "overline":([105,0,106,2,108,4,109,6,110,8],107),
        "white-block":([105,0,106,2,107,4,108],109),
    }
    result={}
    for name,(moves,target) in cases.items():
        with Rapfi(directory) as engine:
            state=reconstruct(moves)
            action=engine.choose(state,.1).action
            if target is not None and action!=target:
                raise ValueError(f"Unexpected Rapfi {name} decision {action}; expected {target}")
            result[name]=dict(action=action,expected=target,identity=engine.identity)
    return result


def game(directory,b,w,opening,seconds,device):
    budget=Budget(seconds=seconds)
    with Rapfi(directory) as engine:
        return continue_game(b,w,opening,(budget,budget),device,cohort=f"Rapfi/{seconds:g}",external=engine)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release",type=Path,required=True)
    cli.add_argument("--config",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=cli.parse_args()
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s")
    args.output.mkdir(parents=True,exist_ok=True)
    cfg=read(args.config)
    meta=provenance(args.release)
    meta["smoke"]=smoke(args.release)
    write(args.output/"rapfi_provenance.json",meta)
    if args.smoke:
        return
    import torch
    import numpy as np
    torch.set_num_threads(1)
    for policy in ("latest-tactical","t31701-p0","latest-p0"):
        decide(policy,reconstruct([]),Budget(simulations=1),np.random.default_rng(0),device=args.device)
    jobs=[]
    for seconds in (.1,1.):
        for policy in ("latest-tactical","t31701-p0","latest-p0"):
            for opening in cfg["openings"][26:27]:
                for b,w in (("rapfi",policy),(policy,"rapfi")):
                    jobs.append((f"{seconds}/{opening['name']}/{b}/{w}",(args.release,b,w,opening,seconds,args.device)))
    with lock(args.output/"rapfi.lock"), sqlite3.connect(args.output/"rapfi.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (kind TEXT, key TEXT, row TEXT, PRIMARY KEY(kind,key))")
        rows=run_units(db,"rapfi",jobs,game)
    export(args.output,rows)


if __name__=="__main__":
    main()
