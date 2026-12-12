"""Frozen strategies shared by the tournament and Portal."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import file_digest
import json
from math import isfinite
import os
from pathlib import Path
from sys import maxsize

from ..core.policy import Decision
from ..phase_2.search import Config, POLICIES
from ..phase_4.mcts import search
from ..phase_4a.variants import decide_variant
from ..phase_4b.variants import PATTERN, TACTICAL, decide_rollout
from ..phase_4c.variants import decide_variant as decide_filtered

PHASE = Path(__file__).resolve().parents[1]
SOURCE = PHASE
MODEL_DIR = Path(os.environ.get("GOMOKU_AI_MODELS", "models")).resolve()
ROOT = SOURCE.parents[1]
REFERENCE = "ddqn-enhanced"
PRESETS = {"Instant": None, "Fast": .1, "Standard": 1., "Strong": 5., "Expert": 30.}
DEMO_PRESETS = {**PRESETS, "Standard": 3.}
SIMULATION_LIMIT = 1_000_000
DEPTH_LIMIT = 225
RULES = "15x15 Freestyle Gomoku, Black first, five or more wins"


@dataclass(frozen=True)
class Strategy:
    label: str
    method: str
    artifact: str | None = None
    representative: bool = False
    backend: str | None = None

    @property
    def searches(self):
        return self.method not in {"Random", "Tactical", "Pattern Heuristic", "ddqn", "ddqn-tactical", "az-raw"}


STRATEGIES = {
    "random": Strategy("Random", "Random", representative=True),
    "tactical": Strategy("Tactical Heuristic", "Tactical", representative=True),
    "pattern": Strategy("Pattern Heuristic", "Pattern Heuristic", representative=True),
    "ab": Strategy("Classical Alpha-Beta", "Alpha-Beta", representative=True),
    "ab-inc": Strategy("Incremental Alpha-Beta", "incremental-ab", backend="cpu"),
    "rapfi-250615": Strategy("Rapfi 250615 · chronological", "rapfi", backend="native-process"),
    "ddqn-original": Strategy("Original DDQN 1M", "ddqn", "ddqn-original", True),
    REFERENCE: Strategy("Enhanced DDQN 1M", "ddqn", REFERENCE, True),
    "ddqn-500k": Strategy("Enhanced DDQN 500k", "ddqn", "ddqn-500k"),
    "ddqn-750k": Strategy("Enhanced DDQN 750k", "ddqn", "ddqn-750k"),
    "uct": Strategy("Original UCT", "uct", representative=True),
    "radius": Strategy("Radius 2 Random MCTS", "radius", representative=True),
    "tactical-mcts": Strategy("Tactical Rollout MCTS", "tactical-mcts", representative=True),
    "pattern-mcts": Strategy("Pattern Rollout MCTS", "pattern-mcts", representative=True),
    "c1": Strategy("C1 Root Tactical-filtered MCTS", "C1", representative=True),
    "c2": Strategy("C2 All-tree Tactical-filtered MCTS", "C2", representative=True),
    "neural-ab-p": Strategy("Neural AB-P", "Neural AB-P", "az-2400", True),
    "neural-ab-pv": Strategy("Neural AB-PV", "Neural AB-PV", "az-2400", True),
    "initial-p0": Strategy("Initial DDQN-P0", "p0", REFERENCE, True),
}

for checkpoint, label, modes in (
    ("az-original", "Original AZ 4,000", ("az-raw", "pure")),
    ("az-2400", "Enhanced AZ 2,400", ("az-raw", "pure", "enhanced")),
    ("az-4000", "Enhanced AZ 4,000", ("az-raw", "pure", "enhanced")),
    ("t31701", "Phase 7 t31701", ("ddqn", "ddqn-tactical", "p0", "pv", "r2")),
    ("t108850", "Phase 7 t108850", ("ddqn", "p0")),
    ("latest", "Phase 7 latest", ("ddqn", "ddqn-tactical", "p0", "pv", "r2")),
):
    for mode in modes:
        suffix = {"ddqn": "raw", "ddqn-tactical": "tactical", "az-raw": "raw"}.get(mode, mode)
        tag = {"ddqn": "Raw", "ddqn-tactical": "Raw + Tactical", "az-raw": "Raw", "pure": "Pure PUCT",
               "enhanced": "Enhanced PUCT", "p0": "P0", "pv": "PV", "r2": "P0 Adaptive Reuse"}[mode]
        representative = checkpoint in {"az-original", "az-2400"} or (checkpoint, mode) in {
            ("t31701", "p0"), ("latest", "ddqn-tactical"), ("latest", "p0")}
        STRATEGIES[f"{checkpoint}-{suffix}"] = Strategy(f"{label} · {tag}", mode, checkpoint, representative)

for checkpoint in ("latest", "t31701"):
    for variant in ("S0", "S1", "S2", "S3"):
        STRATEGIES[f"{checkpoint}-{variant.lower()}"] = Strategy(
            f"Phase 7D {checkpoint} · {variant}", variant, checkpoint,
            backend="baseline" if variant=="S0" else "cuda-graph")


def demo_variant():
    path = SOURCE/"final_integration/closure/results/selection.json"
    if path.is_file():
        selected = document(path)
        if (selected.get("variant") in {"S2","S3"} and selected.get("verified_games")==44
                and selected.get("sha256")==artifacts()["latest"][1]):
            return selected["variant"].lower()
    return "s2"


def unavailable(key, device):
    strategy = STRATEGIES[key]
    if strategy.artifact and not artifacts()[strategy.artifact][0].is_file():
        return "缺少權重"
    if strategy.backend in {"baseline", "cuda-graph"}:
        if device != "cuda":
            return "需要 CUDA 環境"
        import torch
        if not torch.cuda.is_available():
            return "CUDA 不可用"
    if strategy.method=="rapfi":
        from ..phase_7d.rapfi_audit import RELEASE_DIR
        from .rapfi import ENGINE
        if not (RELEASE_DIR/ENGINE).is_file():
            return "缺少 Rapfi 250615"
    return None


def identity(key, budget, device):
    strategy = STRATEGIES[key]
    artifact = artifacts()[strategy.artifact] if strategy.artifact else None
    if strategy.method == "rapfi":
        from .rapfi import EXPECTED
        return dict(id=key,checkpoint="250615",sha256=None,artifacts=EXPECTED,search_version=strategy.method,
                    backend=strategy.backend,device="cpu",budget=asdict(budget))
    return dict(id=key,checkpoint=strategy.artifact,sha256=artifact[1] if artifact else None,
                architecture=artifact[3] if artifact else None,search_version=strategy.method,
                backend=strategy.backend or device,device="cpu" if strategy.backend=="cpu" else device,budget=asdict(budget))

@dataclass(frozen=True)
class Budget:
    seconds: float | None = None
    simulations: int | None = None
    nodes: int | None = None
    depth: int | None = None
    noise: bool = False
    sample_visits: bool = False
    prior_temperature: float = .2
    epsilon: float = 0.

    def __post_init__(self):
        if self.seconds is not None and (not isfinite(self.seconds) or not 0 < self.seconds <= 60):
            raise ValueError("Seconds 必須大於 0 且不超過 60。")
        for value, limit in ((self.simulations,SIMULATION_LIMIT),(self.nodes,2_000_000),(self.depth,DEPTH_LIMIT)):
            if value is not None and (type(value) is not int or not 1 <= value <= limit):
                raise ValueError(f"搜尋計數必須介於 1 和 {limit}。")
        if not isfinite(self.prior_temperature) or not 0 < self.prior_temperature <= 10 or not 0 <= self.epsilon <= 1:
            raise ValueError("不合法的 Prior Temperature 或 ε。")


def document(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache
def artifacts():
    phase3 = "phase_3/enhanced/results/supplementary_evaluation/complete.json"
    models = document(SOURCE / phase3)["models"]
    rows = {}
    for name, key in (("ddqn-original", "original_1000000"), (REFERENCE, "enhanced_1000000"),
                      ("ddqn-500k", "enhanced_500000"), ("ddqn-750k", "enhanced_750000")):
        row = models[key]
        rows[name] = (MODEL_DIR / f"{name}.model.pt", row["sha256"], "ddqn",
                      "local_v1" if name == "ddqn-original" else "global_context_v1", phase3)
    sources = {
        "az-original": ("phase_5/results/formal_4000", "exp004_phase5/formal_4000", "latest"),
        "az-2400": ("phase_5/results/enhanced", "exp004_phase5/enhanced_az/formal", "transition_26256"),
        "az-4000": ("phase_5/results/enhanced", "exp004_phase5/enhanced_az/formal", "latest"),
        "t31701": ("phase_7/results/formal", "exp004_phase7/formal", "transition_31701"),
        "t108850": ("phase_7/results/formal", "exp004_phase7/formal", "transition_108850"),
        "latest": ("phase_7/results/formal", "exp004_phase7/formal", "latest"),
    }
    for name, (folder, run, stem) in sources.items():
        manifest = folder + "/checkpoint_manifest.json"
        record = document(SOURCE / manifest)[stem]
        metadata = record["metadata"]
        filename = stem + ".model.pt"
        rows[name] = (MODEL_DIR / f"{name}.model.pt", record["sha256"][filename], metadata["kind"],
                      metadata["architecture"], manifest)
    return rows


def file_signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=16)
def checked_file(path, digest, signature):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest or file_signature(path) != signature:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path.name}")


def verified(name):
    path, sha, kind, architecture, _ = artifacts()[name]
    if not path.is_file():
        raise ValueError(f"Missing checkpoint {name}: {path.name}")
    if path.resolve().parent != path.parent.resolve():
        raise ValueError(f"Checkpoint outside registered directory: {name}")
    signature = file_signature(path)
    checked_file(path, sha, signature)
    return path, kind, architecture, signature


@lru_cache(maxsize=12)
def _load(path, kind, architecture, signature, device):
    from ..learning.checkpoints import load_model
    from ..learning.neural import device_for

    net, metadata = load_model(path, kind, device_for(device))
    if metadata.get("architecture", "local_v1") != architecture or file_signature(path) != signature:
        raise ValueError(f"Checkpoint architecture or version mismatch: {path.name}")
    return net


@lru_cache(maxsize=20)
def _inference(net, method, temperature):
    if method in {"p0", "pv", "r2"}:
        from ..phase_7a.evaluator import DDQNInference
        return DDQNInference(net, "DDQN-PV" if method == "pv" else "DDQN-P0", temperature)
    from ..phase_5.batched import BatchInference
    return BatchInference(net)


def evaluator(key, device, temperature=.2):
    strategy = STRATEGIES[key]
    return _inference(_load(*verified(strategy.artifact), device), strategy.method, temperature)


def decide(key, state, budget, rng, *, device="cpu", cancelled=None, session=None, binding=None, detailed=False,
           wall_only=False, moves=None, stream=None):
    strategy = STRATEGIES[key]
    method = strategy.method
    legal = state.legal_actions()
    if not legal or state.winner is not None:
        raise ValueError("A decision requires a legal nonterminal position")
    cfg = Config(depth=budget.depth or DEPTH_LIMIT, nodes=budget.nodes,
                 seconds=budget.seconds if strategy.searches else None, cancelled=cancelled)
    if wall_only and (budget.seconds is None or budget.simulations is not None or budget.nodes is not None):
        raise ValueError("Wall-only evaluation requires a deadline and no simulation or node budget")
    simulations = maxsize if wall_only else budget.simulations or (SIMULATION_LIMIT if budget.seconds is not None else 512)
    options = dict(simulations=simulations, seconds=budget.seconds, cancelled=cancelled)
    if strategy.backend in {"baseline","cuda-graph"}:
        from ..phase_7d.proofs import verify
        from ..phase_7d.validation import decide as hybrid
        error = unavailable(key,device)
        if error:
            raise ValueError(error)
        if budget.noise or budget.sample_visits or budget.prior_temperature!=.2 or budget.epsilon:
            raise ValueError("Phase 7D 必須使用凍結的探索及 prior 設定。")
        result = hybrid(state,rng,strategy.artifact,strategy.backend,method,detailed=detailed,stream=stream,**options)
        proof = result.diagnostics.get("proof")
        if proof is not None:
            if not verify(state,proof) or (proof.value==1 and proof.move!=result.action):
                raise ValueError("獨立檢查未通過，已拒絕搜尋證明。")
            result.diagnostics["proof"] = asdict(proof)
        tactics = result.diagnostics.get("exact_value")
        exact = proof.value if proof is not None else tactics
        result.diagnostics.update(backend=strategy.backend,search_version=method,vcf_enabled=method=="S3",
                                  proof_status={1:"Win",0:"Draw",-1:"Loss"}.get(exact,"Unknown"),
                                  proof_source=result.diagnostics.get("proof_source","solved" if proof else
                                                    result.diagnostics.get("root_reason")),
                                  early_stop=bool(result.diagnostics.get("exact_tactical_decision") or
                                                  proof is not None and proof.value==1))
        return result
    if method=="incremental-ab":
        from ..phase_2.search import alpha_beta
        from ..phase_7d.incremental import IncrementalPatterns
        result = alpha_beta(state,legal,cfg,rng,pattern_factory=IncrementalPatterns)
        result.diagnostics["backend"] = "cpu"
        return result
    if method=="rapfi":
        from ..phase_7d.rapfi_audit import choose_snapshot
        if budget.seconds is None or moves is None or budget.nodes is not None or budget.simulations is not None:
            raise ValueError("Rapfi 需要秒數預算及依落子順序排列的棋譜。")
        return choose_snapshot(state,budget.seconds,moves,cancelled=cancelled)
    if method in POLICIES:
        return POLICIES[method](state, legal, cfg, rng)
    if method == "uct":
        return search(state, rng, collect_metrics=True, **options)
    if method == "radius":
        return decide_variant("C", state, rng, **options)
    if method in {"tactical-mcts", "pattern-mcts"}:
        return decide_rollout(TACTICAL if method == "tactical-mcts" else PATTERN, state, rng, **options)
    if method in {"C1", "C2"}:
        return decide_filtered(method, state, rng, **options)
    if method in {"ddqn", "ddqn-tactical"}:
        from ..phase_3.ddqn import policy
        if method == "ddqn-tactical":
            from ..phase_7b.experiment import tactical
            proof = tactical(state)
            if proof.reason:
                return Decision(int(rng.choice(proof.actions)), dict(candidates=proof.actions, root_reason=proof.reason,
                                exact_value=proof.value, exact_tactical_decision=True, simulations=0))
        return policy(_load(*verified(strategy.artifact), device), state, legal, rng, epsilon=budget.epsilon)
    if method == "az-raw":
        from ..phase_5.az import policy
        return policy(_load(*verified(strategy.artifact), device), state, legal, rng)
    if method.startswith("Neural AB"):
        from ..phase_6.neural_ab import decide as neural_ab
        return neural_ab(method, state, cfg, rng, evaluator(key, device))
    from ..phase_5.batched import drive, puct_requests
    inference = evaluator(key, device, budget.prior_temperature)
    return drive(puct_requests(state, rng, enhanced=method != "pure", collect_metrics=True,
                               detailed=detailed, telemetry=detailed, noise=budget.noise,
                               temperature=budget.sample_visits, session=session, binding=binding,
                               reuse_budget=budget.simulations or 512,
                               session_evaluator=inference if session is not None else None, **options), inference)
