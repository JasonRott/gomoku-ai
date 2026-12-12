"""Session-owned S3 analysis, independent of the engine committing moves."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from threading import Event, Lock, RLock
from time import perf_counter

from filelock import FileLock, Timeout
import numpy as np

from ...final_integration.registry import STRATEGIES, artifacts, unavailable, verified
from ...phase_4.mcts import Cancelled
from ...core.board import Board
from ...phase_5.batched import SearchSession
from ...phase_7a.evaluator import ddqn_outputs
from ...phase_7d.proofs import verify
from ...phase_7d.validation import decide, inference
from .budgets import CONTINUOUS_LIMITS, FIXED_PRESETS
from .probabilities import estimate

POLICY = "latest-s3"
PLAYING_TELEMETRY = frozenset(key for key,strategy in STRATEGIES.items()
                              if strategy.method in {"S2","S3"} and strategy.backend == "cuda-graph")
MODEL_SHA = "8e06518cc52d74393927cef6224ea177e64bdb2acd481e003be621b4d0ba8655"
BACKEND = "cuda-graph"
SIMULATION_CAP = 60000
WALL_CAP = CONTINUOUS_LIMITS["Extended"]
LOW_SUPPORT = 8
AUTO_PREVIEW_SECONDS = 0.9
AUTO_SEARCH_SECONDS = 2.0
REUSE_REFERENCE_SIMULATIONS = 128
GPU_GATE = Lock()
ANALYSIS_SLOT = Lock()


@dataclass(frozen=True)
class Root:
    position: tuple
    job: int
    player: int
    elapsed: float
    simulations: int
    candidates: tuple
    recommended: tuple
    visits: tuple
    q: tuple
    prior: tuple
    neural_q: tuple
    neural_value: float | None
    exact: int | None
    proof_source: str | None
    proof: object
    complete: bool
    source: str
    limit: float | None
    sha256: str = MODEL_SHA
    backend: str = BACKEND
    session_id: str | None = None
    reuse_hit: bool = False
    inherited_visits: float = 0.
    strategy: str = POLICY
    chosen: int | None = None

    @property
    def position_id(self):
        return sha256(bytes(self.position)).hexdigest()

    @property
    def opening_only(self):
        return not self.position and len(self.candidates) == 1 and self.candidates == self.recommended

    def outcome(self):
        preferred = self.recommended[0] if self.recommended else None
        q = dict(self.q).get(preferred)
        if self.exact is not None:
            return estimate(None,len(self.position),exact=self.exact),"Exact / Proven"
        if q is not None:
            return estimate(q,len(self.position)),"Search Q"
        return estimate(self.neural_value,len(self.position)),"Neural evaluation · clipped legal max Q"

    def supported_outcome(self):
        if self.exact is not None or (self.recommended and self.simulations >= LOW_SUPPORT
                                      and dict(self.visits).get(self.recommended[0],0) >= LOW_SUPPORT):
            return self.outcome()
        return None, None


def snapshot(state, position, job, elapsed, decision, complete, source, limit, neural=((),None), *, strategy=POLICY):
    d = decision.diagnostics
    proof = d.get("proof")
    if isinstance(proof, dict):
        from ...phase_7d.tournament import decoded
        proof = decoded(proof)
    if proof is not None and (not verify(state,proof) or (proof.value==1 and proof.move!=decision.action)):
        raise ValueError("Independent verification rejected the analysis certificate.")
    visits = d.get("visits",{})
    supported = sorted((int(a) for a,v in visits.items() if v>0),key=lambda a:(-visits[a],a))
    exact = proof.value if proof is not None else d.get("exact_value")
    if (supported and decision.action in supported) or proof is not None or d.get("exact_tactical_decision"):
        recommended = (int(decision.action),*(a for a in supported if a!=decision.action) )[:3]
    else:
        recommended = tuple(supported[:3])
    candidates = tuple(d.get("candidates") or recommended)
    if not position and candidates == (decision.action,):
        recommended = candidates
    q = tuple((int(a),float(value)) for a,value in d.get("q_values",{}).items() if visits.get(a,0)>0)
    if not neural[0] and d.get("native_q_values"):
        neural = tuple(d["native_q_values"].items()),d.get("native_value")
    sha = MODEL_SHA if strategy == POLICY else artifacts()[STRATEGIES[strategy].artifact][1]
    return Root(position,job,state.player,elapsed,d.get("simulations",0),
                candidates,recommended,tuple(visits.items()),q,
                tuple(d.get("probabilities",{}).items()),neural[0],neural[1],exact,
                d.get("proof_source") or ("solved" if proof is not None else d.get("root_reason")),
                proof,complete,source,limit,sha256=sha,reuse_hit=d.get("reuse_hit",False),
                inherited_visits=d.get("effective_inherited",0.),strategy=strategy,chosen=decision.action)


def validate_history(frame, state):
    """Check loaded diagnostics before replay treats a claimed exact value as proven."""
    from ...phase_7d.proofs import Proof
    from ...phase_7d.tournament import decoded

    strategy = frame.get("strategy",POLICY)
    source = frame.get("source")
    if ((source == "Independent Analysis" and strategy != POLICY)
            or (source == "Playing Engine Telemetry" and strategy not in PLAYING_TELEMETRY)
            or source not in {"Independent Analysis","Playing Engine Telemetry"}):
        raise ValueError("分析記錄的來源與策略不符。")
    sha = MODEL_SHA if strategy == POLICY else artifacts()[STRATEGIES[strategy].artifact][1]
    if frame.get("sha256")!=sha or frame.get("backend")!=BACKEND or frame.get("player")!=state.player:
        raise ValueError("分析記錄的模型或行棋方不符。")
    legal = set(state.legal_actions())
    if not set(frame["recommended"])<=legal or (frame.get("chosen") is not None and frame["chosen"] not in legal):
        raise ValueError("分析記錄包含非法推薦。")
    for key in ("elapsed","simulations"):
        if not isfinite(frame[key]) or frame[key]<0:
            raise ValueError("分析記錄的預算或計數無效。")
    if frame["limit"] is not None and (not isfinite(frame["limit"]) or frame["limit"]<=0):
        raise ValueError("分析記錄的時間上限無效。")
    for key in ("q","visits"):
        for move,value in frame[key]:
            if move not in legal or not isfinite(value):
                raise ValueError("分析記錄的估值無效。")
    if frame["proof"] is not None:
        proof = decoded(frame["proof"])
        if not verify(state,proof) or proof.value!=frame["exact"]:
            raise ValueError("未能驗證匯入的精確證書。")
    elif frame["exact"] is not None and not verify(state,Proof(frame["exact"],"exact")):
        raise ValueError("匯入的局部戰術結果無法驗證。")


@dataclass
class Work:
    id: int
    position: tuple
    state: object
    seed: int
    limit: float | None
    mode: str
    stop: Event
    pause: Event
    started: float


class LiveAnalysis:
    def __init__(self):
        self.lock = RLock()
        self.mode = "continuous"
        self.preference = "reference"
        self.fixed = FIXED_PRESETS["Standard"]
        self.limit = CONTINUOUS_LIMITS["Standard"]
        self.work = None
        self.position = None
        self.latest = None
        self.series = []
        self.history = {}
        self.status = "Ready"
        self.serial = 0
        self.halted = False
        self.session_id = None
        self._reuse = None
        self._preview = None

    def cancel(self, *, clear=False):
        with self.lock:
            if self.work:
                self.work.stop.set()
            self.work = None
            if clear:
                self.latest = None
                self.series.clear()
            self.status = "Stopped"

    def configure(self, mode, fixed, limit, *, preference=None):
        with self.lock:
            preference = self.preference if preference is None else preference
            if (mode,fixed,limit,preference)!=(self.mode,self.fixed,self.limit,self.preference):
                self.cancel(clear=True)
                self.mode,self.fixed,self.limit = mode,fixed,limit
                self.preference = preference
                self.halted = False
                self._reuse = None
                self._preview = None

    def can_relay(self, policy, budget):
        with self.lock:
            use_engine = policy == POLICY or (self.preference == "playing" and policy in PLAYING_TELEMETRY)
            return use_engine and (self.mode == "continuous" or (
                self.mode == "fixed" and budget.seconds == self.fixed and
                budget.simulations is None and budget.nodes is None and budget.depth is None
            ))

    def uses_playing_telemetry(self, job):
        return job is not None and not job.cancelled.is_set() and self.can_relay(job.policy,job.budget)

    def defer_auto(self, position, *, now):
        """Give an independent recommendation a bounded window before a fast AI move."""
        with self.lock:
            if self.mode == "off" or (self.halted and self.position == position):
                return False
            if self._preview is None or self._preview[0] != position:
                self._preview = (position,now,None)
            _, started, visible = self._preview
            root = self.latest if self.position == position else None
            if visible is None and root and root.recommended and (
                root.opening_only or root.exact is not None or root.simulations == 0
                or root.supported_outcome()[0] is not None
            ):
                visible = now
                self._preview = (position,started,visible)
            return now < started + AUTO_SEARCH_SECONDS + AUTO_PREVIEW_SECONDS and (
                (root is None or not root.complete) if visible is None else now < visible + AUTO_PREVIEW_SECONDS
            )

    def claim(self, position, state, seed, *, playing=False, preview=False):
        with self.lock:
            if position != self.position:
                self.cancel(clear=True)
                self.position = position
                self.halted = False
            if self.mode=="off" or self.halted or self.work or (self.latest and self.latest.complete):
                return None
            if playing:
                self.status = "Paused for Playing Engine"
                return None
            self.serial += 1
            limit = self.fixed if self.mode=="fixed" else self.limit
            if preview:
                limit = min(limit or WALL_CAP,AUTO_SEARCH_SECONDS)
            self.work = Work(self.serial,position,state,seed,limit,self.mode,Event(),Event(),perf_counter())
            return self.work

    def publish(self, work, root=None, *, status="Analyzing"):
        with self.lock:
            if self.work is not work or work.stop.is_set():
                return
            if root is not None:
                root = replace(root,session_id=self.session_id)
                self.latest = root
                self.series.append(root)
                del self.series[:-160]
            self.status = status

    def finished(self, work, status=None):
        with self.lock:
            if self.work is work:
                self.work = None
                if status is not None:
                    self.status = status
                    self.halted = True

    def commit(self, position, action):
        with self.lock:
            if self.latest is not None and self.position == position and self.latest.position==position:
                self.history[len(position)] = {**asdict(self.latest),"actual":int(action),
                                               "position_id":self.latest.position_id}
                self.history[len(position)].pop("session_id")
            self.cancel(clear=True)

    def playing_frame(self, root):
        with self.lock:
            if self.mode=="off" or self.halted or (self.mode=="fixed" and self.fixed!=root.limit):
                return
            if self.position != root.position:
                self.cancel(clear=True)
                self.position = root.position
            if self.work:
                self.work.stop.set()
                self.work = None
            root = replace(root,session_id=self.session_id)
            self.latest = root
            self.series.append(root)
            del self.series[:-160]
            self.status = "Playing Engine Telemetry"
            return True

    def rewind(self, ply):
        with self.lock:
            self.history = {i:frame for i,frame in self.history.items() if i<ply}
            self.cancel(clear=True)
            self.halted = False
            self._reuse = None
            self._preview = None

    def _search_session(self, work):
        """Called only by the analysis worker while it owns ANALYSIS_SLOT."""
        with self.lock:
            if work.mode != "continuous" or self.work is not work or work.stop.is_set():
                return None
            if self._reuse is not None:
                prefix, session = self._reuse
                if work.position[:len(prefix)] == prefix:
                    board = Board.from_snapshot(session.state)
                    for move in work.position[len(prefix):]:
                        board.make(move)
                        session.advance(move,board.snapshot())
                    if session.state == work.state:
                        self._reuse = work.position,session
                        return session
            session = SearchSession(work.state,object(),evaluator=self,discount=True)
            self._reuse = work.position,session
            return session

    def run(self, work, device, *, blocked, gpu_lock, prepare):
        while not work.stop.is_set():
            if ANALYSIS_SLOT.acquire(timeout=.05):
                try:
                    return self._run(work,device,blocked=blocked,gpu_lock=gpu_lock,prepare=prepare)
                finally:
                    ANALYSIS_SLOT.release()
            self.publish(work,status="Waiting for analysis slot")

    def _run(self, work, device, *, blocked, gpu_lock, prepare):
        if work.state.winner is not None:
            from ...core.policy import Decision
            state = work.state
            root = snapshot(state,work.position,work.id,0.,Decision(None,dict(
                exact_value=state.winner*state.player,proof_source="terminal")),True,"Rules",work.limit)
            self.publish(work,root,status="Terminal")
            self.finished(work)
            return
        if unavailable(POLICY,device) or artifacts()["latest"][1]!=MODEL_SHA:
            self.finished(work,"Unavailable · latest S3 CUDA Graph")
            return
        verified("latest")
        seconds = min(work.limit or WALL_CAP,WALL_CAP)
        began = perf_counter()
        neural = (),None
        calls = 0

        def evaluate(requests):
            nonlocal neural,calls
            waiting = False
            while not work.stop.is_set() and (not waiting or perf_counter()-began < seconds):
                if blocked() or work.pause.is_set():
                    waiting = True
                    self.publish(work,status="Paused" if work.pause.is_set() else "Paused for Playing Engine")
                    work.stop.wait(.03)
                    continue
                with GPU_GATE:
                    if blocked():
                        waiting = True
                        continue
                    try:
                        with FileLock(str(gpu_lock),timeout=0):
                            prepare()
                            evaluator = inference("latest",BACKEND,True)
                            q,_ = evaluator.raw([requests[0][0]])
                            state,actions = requests[0]
                            p,v = ddqn_outputs(q[0],actions,state.legal_actions(),.2)
                            if calls==0:
                                neural = tuple((a,float(q[0,a])) for a in state.legal_actions()),v
                            calls += 1
                            return [(p,v)]
                    except Timeout:
                        waiting = True
                        self.publish(work,status="Waiting for GPU")
                work.stop.wait(.03)
            raise Cancelled

        def report(result, complete=False):
            while work.pause.is_set() and not work.stop.is_set() and perf_counter()-began < seconds:
                self.publish(work,status="Paused")
                work.stop.wait(.03)
            root = snapshot(work.state,work.position,work.id,perf_counter()-began,
                            result,complete,"Independent Analysis",work.limit,neural)
            self.publish(work,root,status="Completed" if complete else "Analyzing")

        rng = np.random.default_rng(np.random.SeedSequence(work.seed,spawn_key=(541,len(work.position))))
        session = self._search_session(work)
        try:
            result = decide(work.state,rng,"latest",BACKEND,"S3",simulations=SIMULATION_CAP,
                            seconds=seconds,recorder=evaluate,cancelled=work.stop,stream=report,stop_on_proof=True,
                            stream_interval=.2,session=session,reuse_budget=REUSE_REFERENCE_SIMULATIONS)
            report(result,True)
        except Cancelled:
            if not work.stop.is_set():
                with self.lock:
                    if self.work is work and self.latest is not None:
                        self.latest = replace(self.latest,complete=True)
                self.finished(work,"Analysis limit reached while waiting")
        finally:
            self.finished(work)
