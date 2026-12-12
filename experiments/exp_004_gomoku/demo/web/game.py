"""Session-local state, commands and the single committer for Gomoku."""

from collections import deque
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from tempfile import gettempdir
from threading import Event, RLock
from time import perf_counter

from filelock import FileLock, Timeout
import numpy as np

from ...core.board import Board, Snapshot
from ...core.policy import Decision
from ...phase_2.search import Config
from ...final_integration.registry import Budget, STRATEGIES, decide, evaluator, identity, verified
from ..session import choose, replay
from .artifacts import ARTIFACT_ID, ArtifactError, verified_weights
from .live import GPU_GATE, LiveAnalysis, validate_history

POLICIES = ("Human", "Random", "Tactical", "Enhanced DDQN", *STRATEGIES)
ALIAS = {"Random":"random", "Tactical":"tactical", "Enhanced DDQN":"ddqn-enhanced"}
DEFAULT_SEED = 404
MAX_SEED = 2**32 - 1
NEURAL_LOCK = Path(gettempdir()) / "jason-research-portal-gomoku-neural.lock"


@dataclass(frozen=True)
class Settings:
    black: str = "Human"
    white: str = "Tactical"
    seed: int = DEFAULT_SEED
    black_budget: Budget = Budget(simulations=512)
    white_budget: Budget = Budget(simulations=512)

    def __post_init__(self):
        if self.black not in POLICIES or self.white not in POLICIES:
            raise ValueError("請選擇有效的雙方策略。")
        if type(self.seed) is not int or not 0 <= self.seed <= MAX_SEED:
            raise ValueError(f"Seed 須為 0 到 {MAX_SEED} 的整數。")


@dataclass(frozen=True)
class Job:
    generation: int
    version: int
    state: Snapshot
    policy: str
    seed: int
    ply: int
    cancelled: Event
    budget: Budget = Budget(simulations=512)
    binding: object = None
    reuse: dict = field(default_factory=dict, compare=False)
    analysis: bool = False
    moves: tuple[int, ...] = ()
    started: float | None = None


@dataclass(frozen=True)
class Move:
    player: int
    policy: str
    action: int
    diagnostics: dict


@dataclass(frozen=True)
class View:
    state: Snapshot
    ply: int
    version: int
    settings: Settings
    active: bool
    auto: bool
    working: bool
    policy: str
    last: Move | None
    notice: str


@cache
def _prepare_torch() -> None:
    import torch

    torch.set_num_threads(1)


def calculate(job: Job, device: str = "cpu", stream=None) -> Decision:
    config = Config(cancelled=job.cancelled)
    if job.policy not in STRATEGIES and job.policy != "Enhanced DDQN":
        return choose(job.state, job.policy, config, job.seed, job.ply)
    key = ALIAS.get(job.policy,job.policy)
    strategy = STRATEGIES[key]
    try:
        with GPU_GATE, FileLock(str(NEURAL_LOCK), timeout=0):
            _prepare_torch()
            if job.policy == "Enhanced DDQN":
                weights = verified_weights(ARTIFACT_ID)
                return choose(job.state, "DDQN", config, job.seed, job.ply, ddqn_path=weights, device=device)
            if strategy.artifact:
                verified(strategy.artifact)
            session = None
            if strategy.method == "r2" and job.binding is not None:
                from ...phase_5.batched import SearchSession
                infer = evaluator(key,device,job.budget.prior_temperature)
                session = job.reuse.get("session")
                if session is None or session.evaluator is not infer:
                    session = SearchSession(job.state,job.binding,evaluator=infer,discount=True)
                    job.reuse["session"] = session
            rng = np.random.default_rng(np.random.SeedSequence(job.seed,spawn_key=(0,job.ply,int(job.state.player==-1))))
            start = perf_counter()
            decision = decide(key,job.state,job.budget,rng,device=device,cancelled=job.cancelled,
                              session=session,binding=job.binding,detailed=True,moves=job.moves,stream=stream)
            decision.diagnostics["strategy"] = identity(key,job.budget,device)
            d = decision.diagnostics
            search_elapsed = perf_counter()-start
            d["stop_reason"] = (d.get("proof_source") if d.get("early_stop") else
                                "deadline" if strategy.searches and job.budget.seconds is not None
                                and search_elapsed>=job.budget.seconds else
                                "search-returned" if strategy.searches else "native")
            d["search_seconds"] = search_elapsed
            if job.cancelled.is_set():
                from ...phase_4.mcts import Cancelled
                raise Cancelled
            graph_phase = strategy.method in {"S0","S1","S2","S3"}
            inspect = job.analysis or (graph_phase and d["simulations"] > 0)
            if inspect and strategy.artifact:
                from ...final_integration.registry import artifacts, _load
                from ...phase_7a.evaluator import DDQNInference, ddqn_outputs
                path = verified(strategy.artifact)
                net = _load(*path,device)
                legal = job.state.legal_actions()
                if artifacts()[strategy.artifact][2] == "ddqn":
                    if graph_phase:
                        from ...phase_7d.validation import inference
                        raw = inference(strategy.artifact,strategy.backend,True)
                    else:
                        raw = DDQNInference(net)
                    q_values, _ = raw.raw([job.state])
                    q = q_values[0]
                    probs,value = ddqn_outputs(q,legal,legal,job.budget.prior_temperature)
                    decision.diagnostics["native_q_values"] = {a:float(q[a]) for a in legal}
                    decision.diagnostics["native_prior"] = dict(zip(legal,map(float,probs),strict=True))
                    if graph_phase or strategy.method == "pv":
                        decision.diagnostics["native_value"] = value
                else:
                    from ...phase_5.az import predict
                    probs,value = predict(net,job.state,legal)
                    decision.diagnostics["native_prior"] = dict(zip(legal,map(float,probs),strict=True))
                    decision.diagnostics["native_value"] = value
            decision.diagnostics["wall_seconds"] = perf_counter()-start
            return decision
    except Timeout as exc:
        raise ArtifactError("另一個本機 Portal 工作正在執行神經推論，請稍後重試。") from exc
    except ArtifactError:
        raise
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        raise ArtifactError(f"{strategy.label} 執行失敗。{exc}") from exc


def calculate_continuation(black, white, opening, budgets, device, cancelled, progress=None):
    from ...final_integration.tournament import continue_game

    try:
        with GPU_GATE, FileLock(str(NEURAL_LOCK), timeout=0):
            _prepare_torch()
            return continue_game(black,white,opening,budgets,device,cancel=cancelled,progress=progress)
    except Timeout as exc:
        raise ArtifactError("另一個本機 Portal 工作正在執行，請稍後重試。") from exc


class Game:
    def __init__(self):
        self._lock = RLock()
        self._requests = deque(maxlen=256)
        self._board = Board()
        self._settings = Settings()
        self._version = self._generation = 0
        self._active = self._auto = self._single_step = False
        self._job = None
        self._last = None
        self._notice = ""
        self._binding = object()
        self._trees = {}
        self._move_log = []
        self.analysis = LiveAnalysis()

    def _policy(self):
        return self._settings.black if self._board.player == 1 else self._settings.white

    def view(self) -> View:
        with self._lock:
            # Diagnostics are written only when a move commits.
            return View(self._board.snapshot(), len(self._board.history), self._version, self._settings,
                        self._active, self._auto, self._job is not None or self._single_step, self._policy(),
                        self._last, self._notice)

    def trajectory(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(entry[0] for entry in self._board.history)

    def record(self):
        with self._lock:
            return dict(schema=1,size=15,seed=self._settings.seed,moves=list(self.trajectory()),
                        settings=asdict(self._settings),decisions=list(self._move_log),winner=self._board.winner,
                        analysis=list(self.analysis.history.values()))

    def playing_job(self):
        with self._lock:
            return self._job

    def publish_playing(self, job, root):
        with self._lock:
            if self._job is job and not job.cancelled.is_set():
                return self.analysis.playing_frame(root)
            return False

    def _advance_trees(self, action):
        for session in self._trees.values():
            session.advance(action,self._board.snapshot())

    def command(self, name: str, version: int, request_id: str, *, settings=None, action=None) -> bool:
        with self._lock:
            if request_id in self._requests or version != self._version:
                return False
            self._requests.append(request_id)
            self._notice = ""
            try:
                self._apply(name, settings, action)
            except ValueError as exc:
                self._notice = str(exc)
                return False
            self._version += 1
            return True

    def _apply(self, name, settings, action):
        if name == "reset":
            self._cancel()
            self.analysis.rewind(0)
            self._board = Board()
            self._move_log.clear()
            self._active = False
            self._last = None
            self._notice = "棋局已重設。"
            return
        if name == "start":
            if self._active or not isinstance(settings, Settings):
                raise ValueError("請先重設棋局，再套用設定。")
            self._settings = settings
            self._active = True
            return
        if name == "pause":
            self._cancel()
            self._notice = "已暫停，未提交的決策已取消。"
            return
        if name == "undo":
            if not self._board.history:
                raise ValueError("目前沒有可悔棋的落子。")
            self._cancel()
            self._board.unmake()
            self.analysis.rewind(len(self._board.history))
            self._move_log[:] = [r for r in self._move_log if r["ply"] < len(self._board.history)]
            self._last = None
            return
        if name == "load":
            try:
                backup = replay(action)
                candidate = action.get("settings")
                if candidate is not None:
                    candidate = dict(candidate)
                    for field in ("black_budget","white_budget"):
                        candidate[field] = Budget(**candidate.get(field,{}))
                    settings = Settings(**candidate)
                restored = settings or Settings(seed=action["seed"])
                imported = action.get("decisions",[])
                if not isinstance(imported,list) or len(imported)>len(backup.history):
                    raise ValueError("逐手資料筆數錯誤。")
                for entry in imported:
                    ply = entry["ply"]
                    if (type(ply) is not int or not 0<=ply<len(backup.history)
                            or entry["action"]!=action["moves"][ply]
                            or entry["player"]!=(1 if ply%2==0 else -1)):
                        raise ValueError("逐手資料與棋譜不符。")
                frames = action.get("analysis",[])
                if not isinstance(frames,list) or len(frames)>len(backup.history):
                    raise ValueError("分析記錄筆數錯誤。")
                analysis = {}
                for frame in frames:
                    prefix = frame["position"]
                    ply = len(prefix)
                    if (not isinstance(prefix,list) or ply>=len(backup.history) or prefix!=action["moves"][:ply]
                            or frame["actual"]!=action["moves"][ply] or ply in analysis):
                        raise ValueError("分析記錄與棋譜不符。")
                    position = replay(dict(schema=1,size=15,seed=action["seed"],moves=prefix)).snapshot()
                    validate_history(frame,position)
                    analysis[ply] = frame
            except (KeyError, TypeError, ValueError, RecursionError) as exc:
                raise ValueError("棋譜、設定或初始局面不合法。") from exc
            self._cancel()
            self._settings = restored
            self._board = backup
            self.analysis.rewind(0)
            self.analysis.history.update(analysis)
            self._move_log[:] = imported
            self._last = None
            self._active = True
            return
        if not self._active or self._board.winner is not None:
            raise ValueError("請開始一局尚未終局的棋局。")
        if self._job or self._single_step:
            raise ValueError("已有一手決策在處理中。")
        if name == "auto":
            self._auto = True
        elif name == "step" and self._policy() != "Human" and not self._auto:
            self._single_step = True
        elif name == "move" and self._policy() == "Human":
            player = self._board.player
            position = self.trajectory()
            try:
                self._board.make(action)
            except ValueError as exc:
                raise ValueError("非法落子，請選擇空的交叉點。") from exc
            self._last = Move(player, "Human", int(action), {})
            self.analysis.commit(position,action)
            self._move_log.append(dict(ply=len(self._board.history)-1,player=player,policy="Human",action=int(action)))
            self._advance_trees(action)
            if self._board.winner is not None:
                self._auto = False
        else:
            raise ValueError("目前回合無法執行此操作。")

    def _cancel(self):
        self._generation += 1
        self._auto = self._single_step = False
        if self._job is not None:
            self._job.cancelled.set()
            self._job = None
        self._trees.clear()
        self._binding = object()

    def disconnect(self):
        with self._lock:
            self._cancel()
            self.analysis.cancel()
            self._version += 1
            self._notice = "連線曾中斷，已停止自動對局。"

    def claim(self) -> Job | None:
        with self._lock:
            if not (self._auto or self._single_step) or self._job or self._policy() == "Human":
                return None
            self._single_step = False
            player = self._board.player
            self._job = Job(self._generation, self._version, self._board.snapshot(), self._policy(),
                            self._settings.seed, len(self._board.history), Event(),
                            self._settings.black_budget if player == 1 else self._settings.white_budget,
                            self._binding, {"session":self._trees.get(player)},moves=self.trajectory(),started=perf_counter())
            return self._job

    def finish(self, job: Job, decision: Decision | None, error: str = "") -> bool:
        with self._lock:
            if (self._job is not job or job.version != self._version or job.generation != self._generation
                    or job.state.player != self._board.player or job.cancelled.is_set()):
                return False
            self._job = None
            self._version += 1
            if decision is not None:
                try:
                    self._board.make(decision.action)
                except ValueError:
                    error = "策略回傳非法動作，棋局已暫停。"
                else:
                    self.analysis.commit(job.moves,decision.action)
                    if job.reuse.get("session") is not None:
                        self._trees[job.state.player] = job.reuse["session"]
                    self._advance_trees(decision.action)
                    self._last = Move(job.state.player, job.policy, decision.action, decision.diagnostics)
                    self._move_log.append(dict(ply=job.ply,player=job.state.player,policy=job.policy,
                                               action=int(decision.action),diagnostics=decision.diagnostics))
                    if self._board.winner is not None:
                        self._auto = False
                    return True
            self._auto = False
            self._notice = error or "決策失敗，棋局已暫停。"
            return False
