"""Recovery tests that use small fixtures and never open the formal run."""
import hashlib
import json

import pytest

from experiments.exp_004_gomoku.phase_3.enhanced.runtime import archive_log,lock,newest,recovery_slot


def checkpoint(folder,name,t):
    files={}
    for suffix in ("model.pt","resume.pt"):
        path=folder/f"{name}.{suffix}"
        path.write_bytes(f"{name}:{t}".encode())
        files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/f"{name}.json").write_text(json.dumps({
        "metadata":{"stats":{"transitions":t}},"sha256":files}),encoding="utf-8")
    return folder/f"{name}.resume.pt"


def test_select_actual_newest_and_preserve_fallback(tmp_path):
    checkpoint(tmp_path,"transition_333652",333652)
    latest=checkpoint(tmp_path,"latest",350000)
    slot0=checkpoint(tmp_path,"recovery_0",355285)
    slot1=checkpoint(tmp_path,"recovery_1",360010)
    assert newest(tmp_path)[0]==slot1
    slot1.write_bytes(b"partial checkpoint")
    assert newest(tmp_path)[0]==slot0
    assert recovery_slot(tmp_path,slot0)==1
    (tmp_path/"recovery_0.json").write_bytes(b"{")
    assert newest(tmp_path)[0]==latest


def test_archive_preserves_uncommitted_bytes(tmp_path):
    log=tmp_path/"training.jsonl"
    committed=b'{"transitions": 100}\r\n'
    tail=b'{"transitions": 101}\r\n{"transitions":'
    log.write_bytes(committed+tail)
    archive_log(log,100)
    assert log.read_bytes()==committed
    archive,=tmp_path.glob("interrupted_*.jsonl")
    assert archive.read_bytes()==tail
    archive_log(log,100)
    assert list(tmp_path.glob("interrupted_*.jsonl"))==[archive]


def test_lock_rejects_overlap_and_can_reopen(tmp_path):
    path=tmp_path/".training.lock"
    with lock(path):
        with pytest.raises(RuntimeError,match="run lock"),lock(path):
            pass
    with lock(path):
        assert path.is_file()
