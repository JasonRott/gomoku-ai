"""File locks, cooperative interruption and recovery for the DDQN extension."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import tempfile


SLOTS=("recovery_0","recovery_1")
CHECKPOINT=re.compile(r"latest|recovery_[01]|transition_\d+")


def emit(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}",flush=True)


@contextmanager
def lock(path):
    """Keep the lock file in place so another process always locks the same inode."""
    with path.open("a+b") as file:
        file.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process holds the run lock (or locking failed): {path}") from exc
        yield  # Closing the handle releases the OS lock, including on process termination.


class Stop:
    def __init__(self,path=None):
        self.path=path
        self.requested=False

    def __bool__(self):
        return self.requested or (self.path is not None and self.path.exists())

    def request(self,*_):
        self.requested=True

    @contextmanager
    def signals(self):
        names=("SIGINT","SIGBREAK") if hasattr(signal,"SIGBREAK") else ("SIGINT","SIGTERM")
        previous={getattr(signal,name):signal.signal(getattr(signal,name),self.request) for name in names}
        try:
            yield
        finally:
            for key,handler in previous.items():
                signal.signal(key,handler)


def verify(manifest,document=None):
    emit(f"Verifying SHA-256: {manifest}")
    if document is None:
        document=json.loads(manifest.read_text(encoding="utf-8"))
    for suffix in ("model.pt","resume.pt"):
        path=manifest.with_name(f"{manifest.stem}.{suffix}")
        with path.open("rb") as file:
            actual=hashlib.file_digest(file,"sha256").hexdigest()
        if actual!=document["sha256"][path.name]:
            raise ValueError(f"SHA-256 mismatch: {path}")
    emit(f"SHA-256 verified: {manifest.name}")
    return document


def newest(output):
    candidates=[]
    for path in output.glob("*.json"):
        if not CHECKPOINT.fullmatch(path.stem):
            continue
        try:
            document=json.loads(path.read_text(encoding="utf-8"))
            count=document["metadata"]["stats"]["transitions"]
            if type(count) is not int or count<0:
                raise ValueError("Invalid transition count")
            candidates.append((count,path.stem=="latest",path.stat().st_mtime_ns,path,document))
        except (OSError,ValueError,KeyError,TypeError) as exc:
            emit(f"Skipping invalid checkpoint manifest {path.name}: {exc}")
    candidates.sort(key=lambda item:(*item[:3],item[3].name),reverse=True)
    for _,_,_,path,document in candidates:
        try:
            verify(path,document)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            emit(f"Skipping invalid checkpoint {path.name}: {exc}")
            continue
        return path.with_suffix(".resume.pt"),document
    return None,None


def recovery_slot(output,resumed):
    # If resuming a recovery slot, write the other one first, even if its manifest
    # claims a newer count. Otherwise prefer replacing the least recently published slot.
    name=resumed.name.removesuffix(".resume.pt") if resumed and resumed.parent==output else None
    if name in SLOTS:
        return 1-SLOTS.index(name)

    def age(index):
        manifest=output/f"{SLOTS[index]}.json"
        return manifest.stat().st_mtime_ns if manifest.exists() else -1

    return min(range(len(SLOTS)),key=age)


def archive_log(log,transitions):
    if not log.is_file():
        return
    lines=log.read_bytes().splitlines(keepends=True)
    kept=0
    for line in lines:
        try:
            count=json.loads(line)["transitions"]
            if count>transitions:
                break
        except (ValueError,KeyError,TypeError):
            break
        kept+=1
    if kept==len(lines) and (not lines or lines[-1].endswith(b"\n")):
        return
    if kept<len(lines):
        with tempfile.NamedTemporaryFile(dir=log.parent,prefix="interrupted_",suffix=".jsonl",
                                         delete=False) as archive:
            archive.write(b"".join(lines[kept:]))
        emit(f"Archived {len(lines)-kept:,} JSONL lines beyond recovery at {transitions:,}: {archive.name}")
    prefix=b"".join(lines[:kept])
    temporary=log.with_suffix(".tmp")
    temporary.write_bytes(prefix+b"\n" if prefix and not prefix.endswith(b"\n") else prefix)
    temporary.replace(log)


def duration(seconds):
    if seconds is None:
        return "--:--:--"
    hours,remain=divmod(int(seconds),3600)
    minutes,secs=divmod(remain,60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"
