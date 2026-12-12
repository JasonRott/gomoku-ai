"""Verify released weights and independently replay the three headline game cohorts."""

from argparse import ArgumentParser
import csv
from hashlib import file_digest
import json
from pathlib import Path

from experiments.exp_004_gomoku.core.board import Board
from experiments.exp_004_gomoku.final_integration.registry import SOURCE
from experiments.exp_004_gomoku.learning.checkpoints import load_model

GAME_TABLES = (
    "final_integration/results/games.csv",
    "phase_7d/results/formal/games.csv",
    "final_integration/closure/results/games/games.csv",
)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    manifest = json.loads((args.models / "manifest.json").read_text(encoding="utf-8"))
    for name, row in manifest["models"].items():
        path = args.models / row["file"]
        with path.open("rb") as checkpoint:
            if file_digest(checkpoint, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Checkpoint hash does not match: {name}")
        if path.stat().st_size != row["bytes"]:
            raise ValueError(f"Checkpoint size does not match: {name}")
        model, metadata = load_model(path, row["kind"], "cpu")
        if model.architecture != row["architecture"] or metadata["architecture"] != row["architecture"]:
            raise ValueError(f"Checkpoint architecture does not match: {name}")
        print(f"{name}: SHA-256 and CPU load pass")
    for relative in GAME_TABLES:
        count = 0
        with (SOURCE / relative).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                board = Board()
                for move in json.loads(row["moves"]):
                    board.make(move)
                if board.winner != int(row["winner"]):
                    raise ValueError(f"Winner mismatch in {relative}, game {row['game']}")
                count += 1
        print(f"{relative}: {count} games replayed")


if __name__ == "__main__":
    main()
