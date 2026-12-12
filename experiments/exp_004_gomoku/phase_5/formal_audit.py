"""Independent five-window replay audit for the formal self-play trace."""
from collections import Counter, defaultdict
from functools import cache
import json
from math import isclose
from pathlib import Path

from ..phase_4a.pilot import write_csv
from .curriculum import canonical, reconstruct, stage
from .formal_cases import fixed_cases, openings

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


@cache
def windows(size):
    axes = []
    postings = [[] for _ in range(size*size)]
    for r in range(size):
        for c in range(size):
            for dr, dc in DIRECTIONS:
                if 0 <= r+4*dr < size and 0 <= c+4*dc < size:
                    line = tuple((r+j*dr)*size+c+j*dc for j in range(5))
                    for a in line:
                        postings[a].append(len(axes))
                    axes.append(line)
    return axes, postings


class Trace:
    def __init__(self, size=15):
        self.cells = [0]*(size*size)
        self.axes, self.postings = windows(size)
        self.contributions = [None]*len(self.axes)
        self.targets = {1: Counter(), -1: Counter()}
        self.ply = 0
        self.winner = None

    @property
    def side(self):
        return 1 if self.ply % 2 == 0 else -1

    def place(self, action):
        if type(action) is not int or not 0 <= action < len(self.cells) or self.cells[action] or self.winner is not None:
            raise ValueError(f"Illegal move {action} at ply {self.ply}")
        self.cells[action] = self.side
        self.ply += 1
        for i in self.postings[action]:
            previous = self.contributions[i]
            if previous:
                side, empty = previous
                self.targets[side][empty] -= 1
                if not self.targets[side][empty]:
                    del self.targets[side][empty]
            self.contributions[i] = None
            axis = self.axes[i]
            values = tuple(self.cells[a] for a in axis)
            black = values.count(1)
            white = values.count(-1)
            if black == 5 or white == 5:
                self.winner = 1 if black == 5 else -1
            elif (black == 4 or white == 4) and not (black and white):
                side = 1 if black == 4 else -1
                empty = axis[values.index(0)]
                self.contributions[i] = (side, empty)
                self.targets[side][empty] += 1
        if self.winner is None and self.ply == len(self.cells):
            self.winner = 0

    def tactical(self, action):
        own, enemy = self.targets[self.side], self.targets[-self.side]
        if own:
            return "win", action in own
        if enemy:
            return ("block" if len(enemy) == 1 else "multiple"), action in enemy
        return "quiet", False


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def audit(run, output, *, require_complete=True, intervals=(100, 300, 600, 1000)):
    games = read_jsonl(run/"games.jsonl")
    rounds = read_jsonl(run/"training.jsonl")
    if len(games) != 20*len(rounds) or (require_complete and len(games) != intervals[-1]):
        raise ValueError("Training trace does not end at the expected committed round")
    reserved = {canonical(reconstruct(m)) for m in (fixed_cases() | openings()).values() if m}
    details = []
    by_interval = defaultdict(Counter)
    by_side = defaultdict(Counter)
    tags = []
    for i, row in enumerate(games, 1):
        if row["game_index"] != i or row["stage"] != stage(i-1, 1000):
            raise ValueError("Game sequence or curriculum label mismatch")
        opening = row["opening"]
        n = row["initial_ply"]
        if i > 1000 and (n != 0 or opening["family"] != "Empty"):
            raise ValueError("Stage C extension must use the empty board")
        moves = row["moves"]
        if n != len(opening["moves"]) or moves[:n] != opening["moves"] or len(moves)-n != row["positions"]:
            raise ValueError("Opening or target count mismatch")
        if n and canonical(reconstruct(opening["moves"])) in reserved:
            raise ValueError("Training opening overlaps a D4 evaluation state")
        counts = Counter()
        trace = Trace()
        interval = next(bound for bound in intervals if i <= bound)
        for ply, action in enumerate(moves):
            if ply >= n:
                kind, hit = trace.tactical(action)
                counts[f"{kind}_opportunities"] += 1
                counts[f"{kind}_hits"] += hit
                by_side[interval, trace.side][f"{kind}_opportunities"] += 1
                by_side[interval, trace.side][f"{kind}_hits"] += hit
            trace.place(action)
        if trace.winner != row["winner"] or trace.winner is None or row["simulations"] != 128*row["positions"]:
            raise ValueError("Training terminal or simulation count mismatch")
        version = row["version"]
        by_interval[interval, row["stage"], version].update(counts)
        tags.extend([(version, row["stage"], opening["family"])]*row["positions"])
        if i % 20 == 0:
            committed = rounds[i//20-1]
            tail = tags[-10000:]
            for index, key in enumerate(("version", "stage", "family")):
                expected = Counter(str(t[index]) for t in tail)
                if expected != committed["replay_composition"][key]:
                    raise ValueError(f"Replay {key} differs from independent FIFO reconstruction")
            eligible = max(0, len(tags)-2048)
            updates, remainder = divmod(8*eligible, 256)
            if (committed["transitions"], committed["buffer"], committed["evictions"], committed["updates"],
                    committed["update_credit"], committed["eligible"]) != (
                    len(tags), len(tail), len(tags)-len(tail), updates, remainder, eligible):
                raise ValueError("Replay occupancy, evictions or credit differs from independent totals")
        details.append(dict(game=i, interval=interval, stage=row["stage"], version=version, family=opening["family"],
                            initial_plies=n, positions=row["positions"], winner=trace.winner,
                            **{f"{kind}_{key}": counts[f"{kind}_{key}"] for kind in ("win", "block", "multiple", "quiet")
                               for key in ("opportunities", "hits")}))
    write_csv(output/"selfplay_tactics.csv", details)
    write_csv(output/"selfplay_tactics_intervals.csv", [
        dict(through_games=bound, stage=stage_name, version=version,
             **{f"{kind}_{key}": c[f"{kind}_{key}"] for kind in ("win", "block", "multiple", "quiet")
                for key in ("opportunities", "hits")})
        for (bound, stage_name, version), c in by_interval.items()
    ])
    if intervals[-1] > 1000:
        write_csv(output/"selfplay_tactics_by_side.csv", [
            dict(through_games=bound, side=side,
                 **{f"{kind}_{key}": c[f"{kind}_{key}"] for kind in ("win", "block", "multiple", "quiet")
                    for key in ("opportunities", "hits")})
            for (bound, side), c in sorted(by_side.items())
        ])
    return rounds, games


def audit_evaluation(config, fixed, holdout, values, games, decisions):
    """Check the saved game and value labels against the independent board."""
    expected = set(config["checkpoints"])
    targets = {}
    for name, moves in config["definitions"].items():
        trace = Trace()
        for action in moves:
            trace.place(action)
        wins = sorted(trace.targets[trace.side])
        threats = sorted(trace.targets[-trace.side])
        if [wins, threats] != [sorted(group) for group in config["labels"][name]]:
            raise ValueError(f"Fixed tactical labels differ from independent replay: {name}")
        if wins or len(threats) >= 2:
            targets["exact_tactical", name, trace.ply] = (trace.side, 1 if wins else -1)
    for index, game in enumerate(holdout):
        moves = json.loads(game["moves"])
        prefix = config["holdout_openings"][game["opening"]]
        winner = int(game["winner"])
        trace = Trace()
        if moves[:len(prefix)] != prefix or int(game["initial_plies"]) != len(prefix):
            raise ValueError("Holdout opening mismatch")
        for ply, action in enumerate(moves):
            if ply >= len(prefix) and ((ply-len(prefix)) % 5 == 0 or ply == len(moves)-1):
                targets["frozen_outcome", f"holdout_{index:02}", ply] = (trace.side, winner*trace.side)
            trace.place(action)
        if trace.winner != winner:
            raise ValueError("Holdout terminal mismatch")
    observed = set()
    for row in values:
        key = (row["source"], row["position"], int(row["ply"]))
        item = row["checkpoint"], key
        side, target = targets[key]
        value = float(row["value"])
        if (item in observed or not -1 <= value <= 1 or
                (int(row["side"]), int(row["target"])) != (side, target) or
                not isclose(float(row["squared_error"]), (value-target)**2)):
            raise ValueError(f"Invalid value example: {item}")
        observed.add(item)
    if observed != {(p, key) for p in expected for key in targets} or len(holdout) != 20:
        raise ValueError("Incomplete holdout evaluation")
    fixed_counts = Counter((row["checkpoint"], row["timing"], int(row["budget"])) for row in fixed)
    planned = {(p, "batch", b): len(config["definitions"]) for p in expected for b in (64, 128, 256)}
    for p in {"1000", str(max(map(int, expected)))}:
        planned.update({(p, "single", b): 6 for b in (64, 128, 256)})
        planned[p, "representative", 1024] = 2
    fixed_keys = {(r["checkpoint"], r["timing"], r["budget"], r["case"]) for r in fixed}
    if fixed_counts != planned or len(fixed_keys) != len(fixed):
        raise ValueError("Incomplete fixed evaluation")
    for row in fixed:
        visits = json.loads(row["visits"])
        visited = sum(n > 0 for n in visits.values())
        budget = int(row["budget"])
        if (len(visits) != int(row["legal"]) or sum(visits.values()) != budget or
                int(row["revisits"]) != budget-visited or row["action"] not in visits or row["raw_action"] not in visits):
            raise ValueError(f"Fixed search accounting mismatch: {row['case']}")
    per_game = defaultdict(list)
    for decision in decisions:
        per_game[decision["game"]].append(decision)
    game_ids = {game["game"] for game in games}
    if len(games) != len(game_ids) or set(per_game) != game_ids:
        raise ValueError("Incomplete paired-game evaluation")
    matched = Counter((game["lane"], int(game["checkpoint"]), game["opponent"], game["opening"], int(game["seed"]),
                       game["white"] == game["subject"], "raw" if game["subject"].startswith("Raw-") else "search")
                      for game in games)
    if matched != Counter(tuple(spec) for group in config["schedules"] for spec in group):
        raise ValueError("Paired-game opening, seed or color differs from the frozen schedule")
    for game in games:
        trace = Trace()
        prefix = config["openings"][game["opening"]]
        moves = json.loads(game["moves"])
        logs = per_game[game["game"]]
        if moves[:len(prefix)] != prefix or len(prefix) != int(game["initial_plies"]) or len(moves)-len(prefix) != len(logs):
            raise ValueError("Paired game prefix or decision count mismatch")
        for action in prefix:
            trace.place(action)
        for action, decision in zip(moves[len(prefix):], logs, strict=True):
            policy = game["black" if trace.side == 1 else "white"]
            if ((trace.ply, trace.side, action, policy) !=
                    (int(decision["ply"]), int(decision["side"]), int(decision["action"]), decision["policy"]) or
                    (policy.startswith("AZ-") and int(decision["simulations"]) != 128)):
                raise ValueError(f"Paired game decision mismatch: {game['game']}")
            trace.place(action)
        reward = trace.winner if game["black"] == game["subject"] else -trace.winner
        if trace.winner != int(game["winner"]) or reward != int(game["subject_reward"]):
            raise ValueError(f"Paired game terminal mismatch: {game['game']}")
