"""Independently replay games and check target and simulation accounting."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

from ...phase_4c.filtering import FORCED_LOSS, MUST_BLOCK, WIN_NOW
from ..curriculum import stage
from ..formal_audit import Trace, read_jsonl
from .experiment import guidance


def replay_selfplay(run, games, *, pilot=False):
    records = read_jsonl(run/"games.jsonl")
    rounds = read_jsonl(run/"training.jsonl")
    if len(records) != games or len(rounds)*20 != games:
        raise ValueError("Incomplete committed self-play")
    sources = Counter()
    per_interval = {}
    all_tags = []
    simulations = 0
    for index, record in enumerate(records):
        full_moves = record["moves"]
        prefix = record["opening"]["moves"]
        targets = record["targets"]
        label = "A" if pilot else stage(index, 4000)
        if (record["game_index"] != index+1 or record["stage"] != label or record["beta"] != guidance(index)
                or full_moves[:len(prefix)] != prefix or record["initial_ply"] != len(prefix)
                or len(full_moves)-len(prefix) != len(targets) or len(targets) != record["positions"]):
            raise ValueError(f"Game metadata mismatch: {index+1}")
        board = Trace()
        for a in prefix:
            board.place(a)
        group = next(bound for bound in (100, 300, 600, 1000, 1200, 2000, 2400, 3000, 4000) if index < bound)
        stats = per_interval.setdefault(group, Counter())
        stats["games"] += 1
        stats[f"winner_{record['winner']}"] += 1
        stats["plies"] += len(full_moves)
        played_simulations = 0
        for action, row in zip(full_moves[len(prefix):], targets, strict=True):
            kind, hit = board.tactical(action)
            color = "black" if board.side == 1 else "white"
            stats[f"{color}_{kind}_opportunities"] += 1
            stats[f"{color}_{kind}_hits"] += hit
            name = {"quiet":"search","win":WIN_NOW,"block":MUST_BLOCK,"multiple":FORCED_LOSS}[kind]
            outcome = record["winner"] * board.side
            expected = (1 if kind == "win" else -1 if kind == "multiple" else outcome)
            exact = kind in ("win","multiple")
            if (row[:6] != [name, kind != "multiple", "exact" if exact else "terminal", expected, outcome,
                            128 if kind == "quiet" else 0] or (kind != "quiet" and not hit)):
                raise ValueError(f"Target or forced action mismatch: game {index+1}, ply {board.ply}")
            if kind == "quiet":
                if board.ply:
                    ar, ac = divmod(action, 15)
                    if not any(stone and max(abs(i//15-ar),abs(i%15-ac)) <= 2 for i,stone in enumerate(board.cells)):
                        raise ValueError("Search action outside Radius 2")
                elif action != 112:
                    raise ValueError("Search on empty board must choose H8")
                if not 0 < row[7] <= 1 or (record["beta"] == 0 and any(row[10:12])):
                    raise ValueError("Search or guidance diagnostics inconsistent")
            elif row[7] is not None or any(row[8:]):
                raise ValueError("Direct tactic must not report search, guidance or noise")
            sources[name] += 1
            all_tags.append((name, record["version"], label, record["opening"]["family"]))
            played_simulations += row[5]
            board.place(action)
        if board.winner != record["winner"] or record["simulations"] != played_simulations:
            raise ValueError(f"Terminal outcome or simulations mismatch: {index+1}")
        simulations += played_simulations
        if (index+1) % 20 == 0:
            r = rounds[index//20]
            tail = all_tags[-10000:]
            eligible = max(0, len(all_tags)-2048)
            updates, credit = divmod(8*eligible,256)
            if (r["games"],r["transitions"],r["evictions"],r["eligible"],r["updates"],r["update_credit"],r["simulations"]) != (
                    index+1,len(all_tags),max(0,len(all_tags)-10000),eligible,updates,credit,simulations):
                raise ValueError("Replay or update counters disagree")
            if Counter(t[0] for t in tail) != r["replay_target_sources"]:
                raise ValueError("Replay target composition disagrees")
            for i,key in enumerate(("version","stage","family"),1):
                if Counter(str(t[i]) for t in tail) != r["replay_composition"][key]:
                    raise ValueError("Replay composition disagrees")
    if not rounds[-1]["updates"] or not all(isfinite(v) for v in (rounds[-1]["policy_loss"], rounds[-1]["value_loss"])):
        raise ValueError("Warm-up or finite optimizer updates not verified")
    return dict(games=games, positions=len(all_tags), simulations=simulations, target_sources=sources,
                intervals=per_interval, unique_games=len({tuple(row["moves"]) for row in records}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    result = replay_selfplay(args.run, args.games, pilot=args.pilot)
    (args.run/"audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key:value for key,value in result.items() if key != "intervals"}), flush=True)


if __name__ == "__main__":
    main()
