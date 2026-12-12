"""Frozen search and batching diagnostics for the Phase 5 pilot."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch

from ..learning.neural import AZ_CONTEXT, Network, device_for
from ..phase_4a.pilot import board_from_moves
from ..phase_4c.cases import positions, reference_wins
from .az import predict
from .batched import BatchInference, drive, puct_requests
from .curriculum import INIT_SEED, Opening
from .selfplay import run_round

SEARCH_SEED = 5505
CASES = ("quiet", "middle", "direct_win", "unique_block", "white_diagonal_gap_win", "white_horizontal_gap_block")
BUDGETS = (64, 128, 256)


def initialize(device, width=64, blocks=4):
    torch.manual_seed(INIT_SEED)
    return Network("az", width, blocks, architecture=AZ_CONTEXT).to(device).eval()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def entropy(values):
    data = np.asarray(values, dtype=float)
    data = data[data > 0]
    return float(-(data * np.log(data)).sum())


def search_rows(model, label):
    boards = positions()
    for case in CASES:
        state = board_from_moves(boards[case]).snapshot()
        legal = state.legal_actions()
        wins, threats = reference_wins(state)
        correct = wins or (threats if len(threats) == 1 else ())
        raw, value = predict(model, state, legal)
        raw_dist = dict(zip(legal, map(float, raw)))
        for budget in BUDGETS:
            inference = BatchInference(model)
            rng = np.random.default_rng(SEARCH_SEED)
            decision = drive(puct_requests(state, rng, simulations=budget, collect_metrics=True), inference)
            d = decision.diagnostics
            visits, q = d["visits"], d["q_values"]
            detail = {a: dict(prior=raw_dist[a], prior_rank=1+int((raw > raw_dist[a]).sum()),
                              visits=visits[a], q=q[a],
                              search_rank=1+sum((visits[b], q[b]) > (visits[a], q[a]) for b in legal)) for a in correct}
            yield dict(checkpoint=label, case=case, budget=budget, legal=len(legal), action=decision.action,
                       raw_action=int(np.random.default_rng(SEARCH_SEED).choice(np.array(legal)[raw == raw.max()])),
                       target_type="win" if wins else "block" if correct else "",
                       hit=int(decision.action in correct) if correct else None,
                       raw_hit=int(int(np.random.default_rng(SEARCH_SEED).choice(np.array(legal)[raw == raw.max()]))
                                   in correct) if correct else None,
                       raw_value=value, root_coverage=sum(n > 0 for n in visits.values())/len(legal),
                       prior_entropy=entropy(raw), visit_entropy=entropy(np.array(list(visits.values()))/budget),
                       seconds=d["seconds"], simulations_per_second=budget/d["seconds"],
                       depth=json.dumps(d["tree_depth_distribution"]), correct=json.dumps(detail),
                       visits=json.dumps(visits), priors=json.dumps(raw_dist), q=json.dumps(q))


class GPUUtilization:
    """Device-level utilization from the existing NVIDIA CLI, if available."""
    def __init__(self, enabled):
        self.enabled = enabled
        self.samples = []
        self.done = Event()
        self.worker = Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.done.is_set():
            try:
                reading = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu",
                                                   "--format=csv,noheader,nounits"], text=True, timeout=3,
                                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                self.samples.append(int(reading.splitlines()[0].strip()))
            except (OSError, ValueError, subprocess.SubprocessError, IndexError):
                break
            self.done.wait(1.0)

    def __enter__(self):
        if self.enabled:
            self.worker.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        if self.worker.is_alive():
            self.worker.join()

    @property
    def average(self):
        return float(np.mean(self.samples)) if self.samples else None


def batch_rows(model, simulations=128, plies=5):
    boards = positions()
    names = ("empty", "quiet", "middle", "edge_opening", "late")
    starts = [Opening("profiling", names[i % len(names)], i, tuple(boards[names[i % len(names)]]))
              for i in range(20)]
    seeds = [SEARCH_SEED + i for i in range(len(starts))]
    cuda = next(model.parameters()).is_cuda
    for batch in (1, 8, 16, 20):
        run_round(model, starts[:batch], seeds[:batch], 4, batch, max_plies=1)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        with GPUUtilization(cuda) as gpu:
            games, s, elapsed = run_round(model, starts, seeds, simulations, batch, max_plies=plies)
        n = sum(game["simulations"] for game in games)
        visits = sum(game["positions"] for game in games)
        row = dict(batch=batch, simulations=simulations, seconds=elapsed, moves=visits,
                   aggregate_simulations_per_second=n/elapsed, neural_evaluations_per_second=s.evaluations/elapsed,
                   effective_batch=s.evaluations/s.calls, positions_per_second=visits/elapsed,
                   cpu_bookkeeping_seconds=s.bookkeeping, cpu_encode_seconds=s.encode, gpu_forward_seconds=s.forward,
                   transfer_seconds=s.transfer, utilization=gpu.average, utilization_samples=len(gpu.samples),
                   peak_memory_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None,
                   batch_histogram=json.dumps(s.histogram))
        print(row, flush=True)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = initialize(device_for(args.device))
    print("Parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    write_csv(args.output / "initial_search.csv", list(search_rows(model, "initial")))
    write_csv(args.output / "batch.csv", list(batch_rows(model)))


if __name__ == "__main__":
    main()
