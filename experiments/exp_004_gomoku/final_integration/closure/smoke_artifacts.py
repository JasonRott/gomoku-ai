"""Local smoke checks using the actual frozen artifacts and shared adapters."""

import argparse
from threading import Event

import numpy as np

from ...phase_5.curriculum import reconstruct
from ...phase_7d.rapfi_audit import RELEASE_DIR, ContinuousRapfi, choose_snapshot
from ...phase_7d import validation
from ..registry import Budget, decide, verified


def cuda():
    import torch

    torch.set_num_threads(1)
    seed = 812310
    moves = (112, 113, 127, 128, 111, 81)
    board = reconstruct(moves)
    for model in ("latest","t31701"):
        weights = verified(model)[0]
        for mode in ("S2","S3"):
            first = validation.decide(board,np.random.default_rng(seed),model,"cuda-graph",mode,
                                      simulations=32,detailed=True)
            second = decide(f"{model}-{mode.lower()}",board,Budget(simulations=32),
                            np.random.default_rng(seed),device="cuda",detailed=True,moves=moves)
            assert first.action == second.action
            for key in ("candidates","visits","q_values","probabilities","simulations"):
                assert first.diagnostics[key] == second.diagnostics[key]
            assert reconstruct(moves) == board
            assert second.diagnostics["backend"] == "cuda-graph"
            print(f"{model} {mode}: checkpoint SHA, CUDA Graph and adapter/core fixed budget agree ({weights.name})")


def rapfi():
    short = .1
    with ContinuousRapfi(RELEASE_DIR) as engine:
        first = engine.choose(reconstruct([]),short,[])
        assert first.action == 112
        prefix = [first.action,0]
        assert engine.choose(reconstruct(prefix),short,prefix).action in reconstruct(prefix).legal_actions()
    assert engine.process.poll() is not None
    threat = [224,108,0,109,1,110,107,111]
    decision = choose_snapshot(reconstruct(threat),short,threat)
    assert decision.action == 112
    stop = Event()
    stop.set()
    try:
        choose_snapshot(reconstruct([]),short,(),cancelled=stop)
    except InterruptedError:
        pass
    else:
        raise AssertionError("Cancelled Rapfi call returned a move")
    print("Rapfi 250615: BEGIN, TURN, chronological snapshot, forced defense and process cleanup")


def desktop():
    import tkinter as tk

    from ...demo.__main__ import Sandbox

    root = tk.Tk()
    root.withdraw()
    demo = Sandbox(root)
    try:
        assert len(demo.board.snapshot().legal_actions()) == 225
        assert {v.get() for v in demo.seats.values()} == {"Human","Alpha-Beta"}
        root.update_idletasks()
    finally:
        demo.close()
    print("Tk Desktop: Sandbox loaded and closed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cuda","rapfi","desktop"))
    args = parser.parse_args()
    {"cuda":cuda,"rapfi":rapfi,"desktop":desktop}[args.device]()


if __name__ == "__main__":
    main()
