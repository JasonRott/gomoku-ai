"""Policy boundary shared by UI, batch, and later learners."""
from dataclasses import dataclass, field
from typing import Protocol

from numpy.random import Generator

from .board import Snapshot


@dataclass(frozen=True)
class Decision:
    action: int
    diagnostics: dict = field(default_factory=dict)


class Policy(Protocol):
    def __call__(self, state: Snapshot, legal: tuple[int, ...], config, rng: Generator) -> Decision: ...
