"""One sequential PUCT coroutine per independent game."""
from copy import deepcopy
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
import torch

from ..core.board import Board
from ..core.policy import Decision
from ..phase_4.mcts import Cancelled, NodeTactics
from ..phase_4.candidates import radius_masks
from ..phase_4b.rollouts import PatternScores, actions_in
from ..phase_3.enhanced.behavior import softmax
from ..phase_4c.filtering import classify, winning_actions_from_masks
from ..learning.neural import planes


@dataclass
class Node:
    legal: np.ndarray
    prior: np.ndarray
    visits: np.ndarray
    total: np.ndarray
    children: dict = field(default_factory=dict)
    geometry: tuple | None = None
    exact: float | None = None
    initial_q: np.ndarray | None = None
    tactics: NodeTactics | None = None
    evaluation: float | None = None

    @classmethod
    def from_prior(cls, legal, prior, *, reusable=False, initial_q=None):
        return cls(legal, prior, np.zeros(len(legal), dtype=float if reusable else np.int32),
                   np.zeros(len(legal)), initial_q=initial_q)

    def q(self):
        if self.initial_q is not None:
            return (self.initial_q + self.total) / (1 + self.visits)
        if self.visits.dtype.kind in "iu":
            return self.total / np.maximum(self.visits, 1)
        return np.divide(self.total,self.visits,out=np.zeros_like(self.total),where=self.visits>0)


class SearchSession:
    """One game's detachable subtree, guarded by an explicit evaluator/game binding."""

    def __init__(self, state, binding, *, evaluator, discount=False):
        self.state=state
        self.binding=binding
        self.evaluator=evaluator
        self.discount=discount
        self.root=None
        self.settings=None
        self.evaluation_key=None

    def advance(self, action, state):
        board=Board.from_snapshot(self.state)
        board.make(action)
        if board.snapshot()!=state:
            raise ValueError("Re-root does not match the actual move")
        if self.root is not None:
            index=int(np.searchsorted(self.root.legal,action))
            self.root=(self.root.children.get(index) if index<len(self.root.legal)
                       and self.root.legal[index]==action else None)
        self.state=state

    def check(self, state, binding, evaluator, settings):
        if (self.state!=state or binding is not self.binding or evaluator is not self.evaluator
                or self.settings not in (None,settings)):
            raise ValueError("Search session position, game, evaluator or settings changed")
        self.settings=settings

    def inherit(self, budget):
        root=self.root
        old=float(root.visits.sum()) if root is not None else 0.
        rho=min(1., .25*budget/old) if self.discount and old else 1.
        if rho<1:
            pending=[root]
            while pending:
                node=pending.pop()
                node.visits*=rho
                node.total*=rho
                pending.extend(node.children.values())
        return root, old, rho


def tree_size(root):
    pending=[root]
    nodes=edges=payload=0
    while pending:
        node=pending.pop()
        nodes+=1
        edges+=len(node.legal)
        payload+=node.legal.nbytes+node.prior.nbytes+node.visits.nbytes+node.total.nbytes
        if node.initial_q is not None:
            payload+=node.initial_q.nbytes
        pending.extend(node.children.values())
    return nodes,edges,payload


def root_geometry(state, masks):
    black = white = nearby = 0
    for action, stone in enumerate(state.cells):
        if stone:
            nearby |= masks[action]
            if stone == 1:
                black |= 1 << action
            else:
                white |= 1 << action
    return black, white, nearby


def enhanced_candidates(board, geometry):
    black, white, nearby = geometry
    occupied = black | white
    empty = ((1 << (board.size * board.size)) - 1) ^ occupied
    wins, attacks = winning_actions_from_masks(board.size, board.player, black, white, empty)
    if wins or attacks:
        return classify(wins, attacks, ())
    center = (board.size - 1) // 2
    return classify((), (), tuple(actions_in(nearby & empty)) if occupied else (center * (board.size + 1),))


def pattern_distribution(board, legal, check):
    return np.asarray(softmax(PatternScores(board).scores(legal, board.player, check), 50.), dtype=np.float64)


def puct_requests(state, rng, *, simulations=128, seconds=None, cancelled=None, c=1.5,
                  noise=False, temperature=False, collect_metrics=False, action_rng=None,
                  enhanced=False, beta=0., uniform_prior=False, zero_value=False,
                  checkpoints=(), observe=None, detailed=False, session=None, binding=None, reuse_budget=None,
                  telemetry=False, session_evaluator=None, collect_evidence=False, solved=None,
                  stream=None, stream_interval=.5, stop_on_proof=False):
    """Yield (snapshot, legal); receive legal priors and a current-player value."""
    if state.winner is not None or simulations < 1:
        raise ValueError("PUCT needs a nonterminal state and positive simulation budget")
    if solved is not None and (not enhanced or noise or temperature):
        raise ValueError("Proof capture requires Enhanced PUCT without exploration noise or sampling")
    started = perf_counter()
    next_stream = started + stream_interval
    board = Board.from_snapshot(state)
    diagnostics_time = 0.
    checkpoints = frozenset(checkpoints)
    if checkpoints and (observe is None or not detailed or min(checkpoints)<1 or max(checkpoints)>simulations):
        raise ValueError("Invalid diagnostic checkpoint schedule")
    use_net = not (uniform_prior and zero_value)

    def check():
        if ((cancelled is not None and cancelled.is_set()) or
                (seconds is not None and perf_counter()-started >= seconds)):
            raise Cancelled

    check()
    if session is not None:
        if not enhanced or binding is None or session_evaluator is None or checkpoints:
            raise ValueError("Persistent search needs Enhanced PUCT, a game binding and a single budget")
        session.check(state,binding,session_evaluator,(c,beta,uniform_prior,zero_value))
        cached=session.root
        inherited,rho=0.,1.
    else:
        cached, inherited, rho=None,0.,1.
    selection_rng = rng if action_rng is None else action_rng
    stats = dict(root_tactic=None, internal_exact=0, internal_singletons=0, guidance_seconds=0.,
                 guidance_tv=0., noise_tv=0., beta=beta)
    masks = radius_masks(state.size) if enhanced else None
    geometry = cached.geometry if cached is not None else root_geometry(state, masks) if enhanced else None
    if enhanced:
        tactic = cached.tactics if cached is not None and cached.tactics is not None else enhanced_candidates(board, geometry)
        legal = tactic.actions
        if tactic.reason:
            return Decision(int(selection_rng.choice(legal)), dict(**(stats | {"root_tactic": tactic.reason}),
                            exact_value=tactic.value, candidate_count=len(legal), root_coverage=None,
                            exact_tactical_decision=True, root_reason=tactic.reason, candidates=legal,
                            probabilities={a: 1/len(legal) for a in legal}, visits={}, q_values={},
                            simulations=0, fallback=False, inference_calls=0, terminal_leaves=0,
                            tree_depth_distribution={}, seconds=perf_counter()-started))
    else:
        legal = state.legal_actions()
    maintenance=0.
    if session is not None:
        mark=perf_counter()
        cached,inherited,rho=session.inherit(simulations if reuse_budget is None else reuse_budget)
        maintenance=perf_counter()-mark
    root_calls=0
    if cached is None:
        prior, q_seed, root_value = None, None, None
        if use_net:
            response = yield state, legal
            prior, root_value = response[:2]
            q_seed=response[2] if len(response)==3 else None
            root_calls=1
        if uniform_prior:
            prior = np.full(len(legal), 1/len(legal))
        prior = np.asarray(prior, dtype=np.float64)
        root = Node.from_prior(np.array(legal),prior,reusable=session is not None,initial_q=q_seed)
        root.geometry = geometry
        root.tactics = tactic if enhanced else None
        if session is not None:
            root.evaluation=root_value
        if session is not None:
            session.root=root
    else:
        root=cached
        if not np.array_equal(root.legal,legal):
            raise ValueError("Cached root candidates differ")
        prior=root.prior
    base_prior=prior
    if enhanced and beta:
        before = perf_counter()
        heuristic = pattern_distribution(board, legal, check)
        stats["guidance_seconds"] = perf_counter() - before
        stats["guidance_tv"] = float(beta * .5 * np.abs(prior - heuristic).sum())
        prior = (1-beta) * prior + beta * heuristic
    if noise:
        noised = .75 * prior + .25 * rng.dirichlet(np.full(len(legal), .03))
        if enhanced:
            stats["noise_tv"] = float(.5 * np.abs(prior - noised).sum())
        prior = noised
    if session is None:
        root.prior=prior
    depths = {}
    terminal = inference_calls = 0
    first = {} if detailed else None
    fresh=np.zeros(len(legal),dtype=int) if session is not None else None
    original=root.visits.copy() if session is not None else None
    completed=0
    cache_hits=0
    nonzero_returns=0

    def decision(total, sample_rng):
        ended = perf_counter()-started-diagnostics_time
        effective=float(root.visits.sum()) if session is not None else total
        action = (int(sample_rng.choice(root.legal, p=root.visits / effective)) if temperature and effective
                  else int(sample_rng.choice(root.legal[root.visits == root.visits.max()])))
        metrics = (dict(**stats, candidate_count=len(legal), root_coverage=float(np.count_nonzero(root.visits)/len(legal)),
                        exact_tactical_decision=False, candidates=legal) if enhanced else {})
        if solved is not None:
            certificate = solved.nodes.get(id(root))
            metrics.update(proof=certificate, proven_nodes=len(solved.nodes))
            if certificate is not None and certificate.value==1:
                action = certificate.move
        if detailed:
            pv = [action] if total else []
            if total:
                child = root.children.get(int(np.searchsorted(root.legal,action)))
                while child is not None and child.exact is None and child.visits.any() and len(pv)<32:
                    choice = int(child.visits.argmax())
                    pv.append(int(child.legal[choice]))
                    child = child.children.get(choice)
            metrics.update(first_visits=first.copy(), pv=pv, root_value=float(root.total.sum()/effective) if effective else None)
        if collect_evidence:
            metrics.update(nonzero_returns=nonzero_returns,base_probabilities=dict(zip(legal,map(float,base_prior))))
        if session is not None:
            fresh_action=int(deepcopy(sample_rng).choice(root.legal[fresh==fresh.max()])) if total else None
            nodes,edges,payload=tree_size(root)
            historical=frozenset(np.flatnonzero(original==original.max())) if inherited else frozenset()
            metrics.update(reuse_hit=cached is not None,inherited_visits=inherited,effective_inherited=inherited*rho,
                           inherited_fraction=inherited*rho/effective if effective else 0.,rho=rho,
                           fresh_visits=dict(zip(legal,map(int,fresh))),
                           inherited_distribution=dict(zip(legal,map(float,original))),
                           fresh_action=fresh_action,history_conflict=bool(historical and fresh_action is not None and
                               int(np.searchsorted(root.legal,fresh_action)) not in historical),
                           cache_hits=cache_hits+int(cached is not None),tree_nodes=nodes,tree_edges=edges,
                           tree_array_bytes=payload,discount_seconds=maintenance,
                           base_probabilities=dict(zip(legal,map(float,base_prior))))
        elif telemetry:
            nodes,edges,payload=tree_size(root)
            metrics.update(tree_nodes=nodes,tree_edges=edges,tree_array_bytes=payload)
        return Decision(action, dict(**metrics, visits=dict(zip(legal, map(float if session is not None else int, root.visits))),
                                     q_values=dict(zip(legal, map(float, root.q()))),
                                     probabilities=dict(zip(legal, map(float, prior))),
                                     simulations=total, fallback=not effective, inference_calls=root_calls+inference_calls,
                                     terminal_leaves=terminal, tree_depth_distribution=depths.copy(),
                                     seconds=ended))

    for n in range(simulations):
        current = root
        count = n
        path = []
        proven=False
        certificate=None
        try:
            while True:
                check()
                if session is not None:
                    count=float(current.visits.sum())
                active_prior=prior if current is root else current.prior
                scale=(count if count>0 else 1.) if session is not None else max(count,1)
                scores = current.q() + c * active_prior * scale**.5 / (1 + current.visits)
                index = int(rng.choice(np.flatnonzero(scores == scores.max())))
                path.append((current, index))
                board.make(current.legal[index])
                if board.winner is not None:
                    v = board.reward(board.player)
                    proven=True
                    terminal += 1
                    if solved is not None:
                        certificate = solved.make_leaf(v,"terminal")
                    break
                child = current.children.get(index)
                if solved is not None and child is not None:
                    certificate = solved.nodes.get(id(child))
                    if certificate is not None:
                        v = certificate.value
                        proven = True
                        break
                if child is None:
                    if enhanced:
                        black, white, nearby = current.geometry
                        action = int(current.legal[index])
                        bit = 1 << action
                        geometry = (black | bit, white, nearby | masks[action]) if board.player == -1 else (
                            black, white | bit, nearby | masks[action])
                        tactic = enhanced_candidates(board, geometry)
                        child_legal = tactic.actions
                        if tactic.reason:
                            child = Node.from_prior(np.array(child_legal), np.ones(len(child_legal)),
                                                    reusable=session is not None)
                            child.geometry, child.exact = geometry, tactic.value
                            child.tactics = tactic
                            current.children[index] = child
                            if child.exact is not None:
                                stats["internal_exact"] += 1
                                v = child.exact
                                proven=True
                                if solved is not None:
                                    certificate = solved.make_leaf(v,"exact")
                                break
                            stats["internal_singletons"] += 1
                            current, count = child, 0
                            continue
                    else:
                        child_legal = board.legal_actions()
                    v = 0.
                    q_seed=None
                    if use_net:
                        response = yield board.snapshot(), child_legal
                        child_prior,v=response[:2]
                        q_seed=response[2] if len(response)==3 else None
                        inference_calls += 1
                    if uniform_prior:
                        child_prior = np.full(len(child_legal),1/len(child_legal))
                    if zero_value:
                        v = 0.
                    child = Node.from_prior(np.array(child_legal), np.asarray(child_prior, dtype=np.float64),
                                            reusable=session is not None,initial_q=q_seed)
                    if enhanced:
                        child.geometry = geometry
                        child.tactics = tactic
                    if session is not None and use_net:
                        child.evaluation=v
                    current.children[index] = child
                    break
                if session is not None:
                    cache_hits+=1
                if child.exact is not None:
                    stats["internal_exact"] += 1
                    v = child.exact
                    proven=True
                    if solved is not None:
                        certificate = solved.make_leaf(v,"exact")
                    break
                # The first arrival evaluates the child before selecting any child edge.
                count = int(current.visits[index]) - 1
                current = child
            if collect_evidence and proven and v!=0:
                nonzero_returns+=1
            for node, index in reversed(path):
                v = -v
                node.visits[index] += 1
                node.total[index] += v
            completed+=1
            if certificate is not None:
                solved.backup(path,certificate)
            if fresh is not None:
                fresh[path[0][1]]+=1
            if detailed:
                first.setdefault(int(root.legal[path[0][1]]), n+1)
            if collect_metrics:
                depth = len(path)
                depths[depth] = depths.get(depth, 0) + 1
        except Cancelled:
            break
        finally:
            for _ in path:
                board.unmake()
        root_proof = solved.nodes.get(id(root)) if solved is not None else None
        if root_proof is not None and (root_proof.value==1 or stop_on_proof):
            break
        if stream is not None and perf_counter() >= next_stream:
            stamp = perf_counter()
            stream(decision(completed, deepcopy(selection_rng)))
            next_stream = stamp + stream_interval
            diagnostics_time += perf_counter() - stamp
        if n+1 in checkpoints:
            stamp = perf_counter()
            observe(n+1, decision(n+1, deepcopy(selection_rng)))
            diagnostics_time += perf_counter()-stamp
    total = completed
    if not total and noise:
        raise Cancelled("No completed training simulation")
    return decision(total, selection_rng)


@dataclass
class InferenceStats:
    calls: int = 0
    evaluations: int = 0
    encode: float = 0.
    transfer: float = 0.
    forward: float = 0.
    bookkeeping: float = 0.
    histogram: dict = field(default_factory=dict)


class BatchInference:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.stats = InferenceStats()

    @torch.inference_mode()
    def __call__(self, requests):
        t = perf_counter()
        packed = np.array([s.cells for s, _ in requests], dtype=np.int8)
        packed *= np.array([s.player for s, _ in requests], dtype=np.int8)[:, None]
        packed = packed.reshape(len(requests), requests[0][0].size, requests[0][0].size)
        mask = np.ones((len(requests), packed.shape[1] * packed.shape[2]), dtype=bool)
        for row, (_, legal) in zip(mask, requests, strict=True):
            row[list(legal)] = False
        encoded = perf_counter()
        x = planes(packed, self.device)
        illegal = torch.as_tensor(mask, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        transferred = perf_counter()
        logits, values = self.model(x)
        probabilities = logits.masked_fill(illegal, -torch.inf).softmax(1)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        computed = perf_counter()
        probabilities, values = probabilities.cpu().numpy(), values.cpu().numpy()
        results = [(probs[list(legal)], float(value))
                   for probs, value, (_, legal) in zip(probabilities, values, requests, strict=True)]
        self.stats.calls += 1
        self.stats.evaluations += len(requests)
        self.stats.histogram[len(requests)] = self.stats.histogram.get(len(requests), 0) + 1
        self.stats.encode += encoded - t
        self.stats.forward += computed - transferred
        self.stats.transfer += transferred - encoded + perf_counter() - computed
        return results


def drive(generator, inference):
    """Single-game path using the same sequential PUCT as round workers."""
    try:
        request = next(generator)
    except StopIteration as done:
        return done.value
    while True:
        result, = inference([request])
        try:
            request = generator.send(result)
        except StopIteration as done:
            if hasattr(inference, "stats"):
                done.value.diagnostics["inference_seconds"] = inference.stats.forward + inference.stats.transfer
            return done.value
