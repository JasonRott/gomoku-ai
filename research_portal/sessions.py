"""In-memory recovery for owned Experiment Sessions in one Portal process."""

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from secrets import token_urlsafe
from time import monotonic
from typing import Generic, Protocol, TypeVar

from .access import Grant


class RecoverableGame(Protocol):
    def disconnect(self) -> None: ...


GameState = TypeVar("GameState", bound=RecoverableGame)


@dataclass
class ExperimentSession(Generic[GameState]):
    id: str
    owner: str
    experiment: str
    game: GameState
    created: datetime
    last_access: float
    connections: dict[str, Grant] = field(default_factory=dict)


class SessionStore(Generic[GameState]):
    """Called synchronously on the Portal event loop. Workers receive only Jobs."""

    def __init__(self, valid: Callable[[Grant], bool], clock=monotonic, idle_age=24 * 3600, capacity=24):
        self._valid = valid
        self._clock = clock
        self._idle_age = idle_age
        self._capacity = capacity
        self._sessions: dict[str, ExperimentSession[GameState]] = {}
        self.closing = False
        self._workers = 0

    @contextmanager
    def computing(self):
        self._workers += 1
        try:
            yield
        finally:
            self._workers -= 1

    def activity(self) -> dict:
        self._sweep()
        states = [session.game.view() for session in self._sessions.values()]
        return {
            "sessions": len(states),
            "ongoing_games": sum(state.active and state.state.winner is None for state in states),
            "queued_or_auto": sum(state.working or state.auto for state in states),
            "running_workers": self._workers,
        }

    def begin_shutdown(self, allow_ongoing_games: bool) -> bool:
        activity = self.activity()
        if (activity["running_workers"] or activity["queued_or_auto"]
                or (activity["ongoing_games"] and not allow_ongoing_games)):
            return False
        self.closing = True
        return True

    def _sweep(self) -> None:
        now = self._clock()
        for sid, session in tuple(self._sessions.items()):
            for client, grant in tuple(session.connections.items()):
                if not self._valid(grant):
                    self.detach(session, client)
            if not session.connections and now - session.last_access >= self._idle_age:
                self._sessions.pop(sid)
                session.game.disconnect()

    def create(self, grant: Grant, experiment: str, factory: Callable[[], GameState]) -> ExperimentSession[GameState]:
        self._sweep()
        if self.closing:
            raise ValueError("Portal 正在停止，暫停新增對局。")
        if not self._valid(grant):
            raise PermissionError
        if len(self._sessions) >= self._capacity:
            raise ValueError("對局數已達上限，請先結束一局。")
        sid = token_urlsafe(18)
        session = ExperimentSession(sid, grant.owner, experiment, factory(), datetime.now(timezone.utc), self._clock())
        self._sessions[sid] = session
        return session

    def find(self, grant: Grant, experiment: str, sid: str) -> ExperimentSession[GameState] | None:
        self._sweep()
        session = self._sessions.get(sid)
        if self._valid(grant) and session and session.owner == grant.owner and session.experiment == experiment:
            return session
        return None

    def list(self, grant: Grant, experiment: str) -> tuple[ExperimentSession[GameState], ...]:
        self._sweep()
        if not self._valid(grant):
            return ()
        return tuple(s for s in reversed(self._sessions.values()) if s.owner == grant.owner and s.experiment == experiment)

    def attach(self, session: ExperimentSession[GameState], grant: Grant, client: str) -> bool:
        if self.find(grant, session.experiment, session.id) is not session:
            return False
        session.connections[client] = grant
        session.last_access = self._clock()
        return True

    def detach(self, session: ExperimentSession[GameState], client: str) -> None:
        if session.connections.pop(client, None) is not None:
            session.last_access = self._clock()
            if not session.connections:
                session.game.disconnect()

    def allowed(self, session: ExperimentSession[GameState], grant: Grant, client: str) -> bool:
        return (not self.closing and self.find(grant, session.experiment, session.id) is session
                and session.connections.get(client) is grant)

    def live(self, session: ExperimentSession[GameState]) -> bool:
        self._sweep()
        return not self.closing and self._sessions.get(session.id) is session and bool(session.connections)

    def end(self, session: ExperimentSession[GameState], grant: Grant, client: str) -> bool:
        if not self.allowed(session, grant, client):
            return False
        del self._sessions[session.id]
        session.connections.clear()
        session.game.disconnect()
        return True
