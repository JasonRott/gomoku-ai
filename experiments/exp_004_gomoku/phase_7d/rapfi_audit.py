"""Audit the pinned Rapfi binary and use chronological BEGIN/TURN for new games."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from ..core.policy import Decision
from ..final_integration.rapfi import EXPECTED, MOVE, Rapfi, provenance
from ..final_integration.registry import PHASE, ROOT, checked_file, file_signature
from ..phase_5.curriculum import reconstruct
from ..phase_5.formal_audit import Trace
from ..phase_5.search_effectiveness.solver import Solver, from_moves
from ..phase_7b.experiment import read, write

RELEASE_DIR = Path(os.environ.get("GOMOKU_AI_RAPFI", "rapfi-250615")).resolve()


def coord(action):
    return f"{action % 15},{action // 15}"


def entries(moves, *, ordered, perspective=None):
    side = (1 if len(moves) % 2 == 0 else -1) if perspective is None else perspective
    chronological = [(move, 1 if (1 if i % 2 == 0 else -1) == side else 2) for i, move in enumerate(moves)]
    return [f"{coord(a)},{field}" for a, field in (chronological if ordered else sorted(chronological))]


class ContinuousRapfi(Rapfi):
    def __enter__(self):
        super().__enter__()
        self.history = []
        return self

    def request(self, state, seconds, commands):
        self.send([f"INFO timeout_turn {round(seconds*1000)}", "INFO time_left 3600000", *commands])
        line, diagnostic = self.receive(MOVE.fullmatch, seconds + 1.)
        x, y = map(int, line.split(","))
        action = 15*y+x
        if not (0 <= x < 15 and 0 <= y < 15) or action not in state.legal_actions():
            raise ValueError(f"Rapfi returned illegal action {line}")
        return Decision(action, dict(engine_diagnostics=diagnostic[-15:]))

    def choose(self, state, seconds, moves):
        if reconstruct(moves) != state or list(moves[:len(self.history)]) != self.history:
            raise ValueError("Continuous Rapfi is not synchronized with the legal game")
        delta = moves[len(self.history):]
        if len(delta) == 1:
            command = f"TURN {coord(delta[0])}"
        elif not moves:
            command = "BEGIN"
        else:
            raise ValueError("Continuous Rapfi requires exactly one intervening move")
        result = self.request(state, seconds, [command])
        self.history = [*moves, result.action]
        return result

    def trace(self, commands=()):
        self.send([*commands, "TRACEBOARD", "ABOUT"])
        _, lines = self.receive(lambda line: "name=" in line and "version=" in line, 5.)
        fields = {}
        for line in lines:
            match = re.match(r"MESSAGE (Hash|Ply|NonPassCount|SideToMove|LastPos|Eval\[Black\]): (.*)", line)
            if match:
                fields[match[1]] = match[2].strip()
        if not {"Hash", "Ply", "NonPassCount", "SideToMove"} <= fields.keys():
            raise RuntimeError(f"TRACEBOARD did not identify position: {fields}")
        return fields


def choose_snapshot(state, seconds, moves, *, cancelled=None):
    """Share the audited chronological prefix and TURN protocol with stateless workers."""
    from ..phase_7c.benchmark import external_stats
    if reconstruct(moves)!=state:
        raise ValueError("Rapfi chronological history does not match the board")
    for filename, digest in EXPECTED.items():
        path = RELEASE_DIR/filename
        checked_file(path,digest,file_signature(path))
    engine = ContinuousRapfi(RELEASE_DIR)
    engine.cancelled = cancelled
    with engine:
        if moves:
            prefix = entries(moves[:-1],ordered=True,perspective=state.player)
            engine.trace(["YXBOARD",*prefix,"DONE"])
        command = [f"TURN {coord(moves[-1])}"] if moves else ["BEGIN"]
        result = engine.request(state,seconds,command)
        depth,selective,nodes,elapsed,rounded = external_stats(result.diagnostics["engine_diagnostics"])
        result.diagnostics.update(backend="native-process",search_version="Rapfi 250615",
                                  completed_depth=depth,selective_depth=selective,nodes=nodes,
                                  engine_ms=elapsed,external_nodes_rounded=rounded,
                                  protocol="BEGIN or chronological YXBOARD + TURN, fresh process")
        return result


def trace_for(moves):
    trace = Trace()
    for action in moves:
        trace.place(action)
    return trace


def trusted_root(moves):
    trace = trace_for(moves)
    black, white = from_moves(moves)
    own, enemy = (black, white) if trace.side == 1 else (white, black)
    return dict(win=sorted(trace.targets[trace.side]), block=sorted(trace.targets[-trace.side]),
                forced3=[x.bit_length()-1 for x in Solver().root_actions(own, enemy, 3)])


def probe(directory, moves, seconds, mode):
    state = reconstruct(moves)
    with ContinuousRapfi(directory) as engine:
        ordered = entries(moves, ordered=mode != "index")
        trace = engine.trace(["YXBOARD", *ordered, "DONE"])
        if mode == "resume_turn":
            # Seed a chronological prefix, then feed the opponent's actual last move.
            # Finish matches from empty using only BEGIN/TURN.
            prefix = entries(moves[:-1], ordered=True, perspective=state.player)
            engine.trace(["YXBOARD", *prefix, "DONE"])
            command = [f"TURN {coord(moves[-1])}"]
        else:
            command = ["BOARD", *ordered, "DONE"] if moves else ["BEGIN"]
        start = perf_counter()
        d = engine.request(state, seconds, command)
        wall = perf_counter()-start
        post = engine.trace()
    logs = d.diagnostics["engine_diagnostics"]
    evaluation = re.findall(r"Eval (\S+)", "\n".join(logs))
    return dict(mode=mode, action=d.action, seconds=wall, trace=trace, post=post,
                last_eval=evaluation[-1] if evaluation else None, log=logs)


def audit(directory, *, seconds=3.):
    source = PHASE/"phase_7c/results"
    with (source/"games.csv").open(encoding="utf-8", newline="") as f:
        historic = {r["game"]:json.loads(r["moves"]) for r in csv.DictReader(f) if r["game"] in ("53","54")}
    cases = read(PHASE/"phase_7b/results/setup.json")["cases"]
    positions = {
        "game53_6": historic["53"][:6], "game53_10": historic["53"][:10],
        "game53_14": historic["53"][:14], "game54_7": historic["54"][:7],
        "game54_9": historic["54"][:9], "game54_13": historic["54"][:13],
        "overline":[105,0,106,2,108,4,109,6,110,8],
        "white_block":[105,0,106,2,107,4,108],
        "forced3":cases["forced3_01"]["moves"],
    }
    results = {}
    for name, moves in positions.items():
        print(f"Rapfi protocol {name}", flush=True)
        authority = trusted_root(moves)
        probes = [probe(directory,moves,seconds,mode) for mode in ("index","chronological","resume_turn")]
        chronological = probes[1]
        resumed = probes[2]
        expected = authority["win"] or (authority["block"] if len(authority["block"]) == 1 else [])
        if (int(chronological["trace"]["Ply"]) != len(moves)
                or int(resumed["post"]["Ply"]) != len(moves)+1
                or expected and any(p["action"] not in expected for p in probes[1:])):
            raise ValueError(f"Chronological Rapfi failed at {name}: {probes[1:]}")
        results[name] = dict(moves=moves, independent=authority, modes=probes)
    with ContinuousRapfi(directory) as engine:
        trajectory = []
        for _ in range(3):
            trajectory.append(engine.choose(reconstruct(trajectory), seconds, trajectory).action)
            trajectory.append(next(a for a in range(225) if a not in trajectory))
        trace = engine.trace()
        if int(trace["Ply"]) != len(trajectory)-1:
            raise ValueError(f"BEGIN/TURN replay failed: {trace}")
    return dict(release=provenance(directory), seconds=seconds, cases=results, continuous=trajectory[:-1],
                protocol="BEGIN/TURN", historical_external_status="Unverified if indexed load differs from legal history",
                mean_call_seconds=mean(p["seconds"] for r in results.values() for p in r["modes"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--rapfi", type=Path, default=RELEASE_DIR)
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, audit(args.rapfi))


if __name__ == "__main__":
    main()
