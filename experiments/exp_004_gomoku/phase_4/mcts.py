"""Shared UCT/PUCT with parent-perspective edge values."""
from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
from time import perf_counter

import numpy as np

from ..core.board import Board
from ..core.policy import Decision
from .candidates import CANDIDATE_GENERATORS, action_at_rank, radius_frontier, radius_masks


@dataclass(frozen=True)
class NodeTactics:
    actions: tuple[int, ...]
    reason: str | None = None
    value: float | None = None  # exact return from the node player's perspective


@dataclass
class Edge:
    prior: float
    visits: int = 0
    total: float = 0.
    child: dict | None = None
    tactics: NodeTactics | None = None

    @property
    def q(self):
        return self.total/self.visits if self.visits else 0.


class Cancelled(RuntimeError):
    pass


def uniform_rollout(board, rng, check, candidate_mode):
    """Return (reward from the starting player's perspective, rollout plies)."""
    start=board.player
    count=0
    masks = radius_masks(board.size) if candidate_mode == "radius_2" else None
    if masks is not None:
        occupied, nearby = radius_frontier(board, masks)
    try:
        while board.winner is None:
            check()
            if masks is None:
                action = int(rng.choice(board.legal_actions()))
            else:
                # Equivalent to regenerating the Chebyshev union after each move.
                available = nearby & ~occupied
                action = action_at_rank(available, int(rng.integers(available.bit_count())))
                occupied |= 1 << action
                nearby |= masks[action]
            board.make(action)
            count+=1
        return board.reward(start), count
    finally:
        for _ in range(count):
            board.unmake()


def rollout(board, rng, check):
    return uniform_rollout(board, rng, check, "full_legal")[0]


def final_action(root, rng, mode, temperature=False):
    """Rank root edges; an empty visit table uses the existing random fallback."""
    actions = list(root)
    counts = np.array([edge.visits for edge in root.values()])
    completed = counts.sum()
    if temperature and completed:
        return int(rng.choice(actions, p=counts/completed))
    leaders = np.array(actions)[counts == counts.max()]
    if mode == "visits_then_q" and completed:
        best_q = max(root[action].q for action in leaders)
        leaders = [action for action in leaders if root[action].q == best_q]
    return int(rng.choice(leaders))


def search(state,rng,simulations=64,seconds=None,cancelled=None,evaluator=None,
           c=None,noise=False,temperature=False, *, candidate_mode="full_legal",
           final_selection="max_visits", rollout_policy=uniform_rollout,
           collect_metrics=False, tactical_filter=None, filter_in_tree=False):
    """Use a fresh tree. A rollout policy must restore its board even on cancellation.

    The optional filter receives a nonterminal board and its geometric candidates.
    Its value applies only at that node and is backed up as an ordinary return.
    """
    if simulations < 1 or state.winner is not None:
        raise ValueError("Search needs a nonterminal state and positive simulation budget")
    if candidate_mode not in CANDIDATE_GENERATORS:
        raise ValueError(f"Unknown candidate mode: {candidate_mode}")
    if final_selection not in ("max_visits", "visits_then_q"):
        raise ValueError(f"Unknown final selection: {final_selection}")
    if temperature and final_selection == "visits_then_q":
        raise ValueError("Visits then Q requires deterministic ranking before random tie-breaking")
    if evaluator and (candidate_mode != "full_legal" or final_selection != "max_visits"):
        raise ValueError("Phase 4A candidate and selection modes apply to UCT")
    if (filter_in_tree and tactical_filter is None) or (tactical_filter and (evaluator or noise or temperature)):
        raise ValueError("Tactical filtering requires a filter and plain UCT")
    started=perf_counter()
    inference=0.
    info_calls=0
    c=(1.5 if evaluator else sqrt(2)) if c is None else c
    board=Board.from_snapshot(state)
    candidates = CANDIDATE_GENERATORS[candidate_mode]
    depths, lengths = Counter(), Counter()
    tactical_nodes = Counter()
    exact_leaves = Counter()
    tree_checks = tree_candidates_before = tree_reduction = terminal_leaves = 0

    def check():
        if ((cancelled is not None and cancelled.is_set())
                or (seconds is not None and perf_counter()-started>=seconds)):
            raise Cancelled

    def expand(need_rollout, legal=None):
        nonlocal inference,info_calls
        if legal is None:
            legal=candidates(board)
        length = None
        if evaluator:
            t=perf_counter()
            priors,value=evaluator(board.snapshot(),legal)
            inference+=perf_counter()-t
            info_calls+=1
        else:
            priors=np.full(len(legal),1/len(legal))
            value = 0.
            if need_rollout:
                value, length = rollout_policy(board, rng, check, candidate_mode)
        return {a:Edge(float(p)) for a,p in zip(legal,priors,strict=True)},value,length

    check()
    root_size = 0
    if tactical_filter:
        root_candidates = candidates(board)
        root_size = len(root_candidates)
        root_tactics = tactical_filter(board, root_candidates)
        if root_tactics.reason is not None:
            actions = root_tactics.actions
            action = int(rng.choice(actions))
            diagnostics = dict(visits=dict.fromkeys(actions, 0), q_values=dict.fromkeys(actions),
                               simulations=0, fallback=False, candidate_count=len(actions), root_coverage=0.,
                               tree_depth_distribution={}, rollout_length_distribution={},
                               exact_tactical_decision=True, root_reason=root_tactics.reason,
                               root_exact_value=root_tactics.value, root_candidates_before=root_size,
                               in_tree_checks=0, in_tree_filtered={}, tree_candidates_before=0,
                               tree_candidate_reduction=0,
                               exact_leaf_returns={}, terminal_leaves=0, timeout=False)
            diagnostics["seconds"] = perf_counter()-started
            return Decision(action, diagnostics)
        root,_,_=expand(False, root_tactics.actions)
    else:
        root,_,_=expand(False)
    if noise:
        if evaluator is None:
            raise ValueError("Root noise requires PUCT")
        perturb=rng.dirichlet(np.full(len(root),.03))
        for edge,p in zip(root.values(),perturb,strict=True):
            edge.prior=.75*edge.prior+.25*p

    interrupted = False
    for _ in range(simulations):
        path=[]
        node=root
        length = None
        try:
            while True:
                check()
                n=sum(e.visits for e in node.values())
                def score(edge):
                    if evaluator:
                        return edge.q+c*edge.prior*sqrt(max(n,1))/(1+edge.visits)
                    return edge.q+c*sqrt(log(max(n,1))/edge.visits) if edge.visits else float("inf")
                scores={a:score(e) for a,e in node.items()}
                best=max(scores.values())
                action=int(rng.choice([a for a,v in scores.items() if v==best]))
                edge=node[action]
                board.make(action)
                path.append(edge)
                if board.winner is not None:
                    value=board.reward(board.player)
                    length = 0
                    if tactical_filter:
                        terminal_leaves += 1
                    break
                if filter_in_tree:
                    if edge.tactics is None:
                        unfiltered = candidates(board)
                        edge.tactics = tactical_filter(board, unfiltered)
                        tree_checks += 1
                        tree_candidates_before += len(unfiltered)
                        if edge.tactics.reason is not None:
                            tactical_nodes[edge.tactics.reason] += 1
                            # Exact leaves have no outgoing tree edges.
                            remaining = 0 if edge.tactics.value is not None else len(edge.tactics.actions)
                            tree_reduction += len(unfiltered) - remaining
                    if edge.tactics.value is not None:
                        value = edge.tactics.value
                        length = 0
                        exact_leaves[edge.tactics.reason] += 1
                        break
                if edge.child is None:
                    if edge.tactics is not None and edge.tactics.reason is not None:
                        # A proved singleton defense is executed inside the tree, even on its first visit.
                        edge.child,_,_=expand(False, edge.tactics.actions)
                    else:
                        legal = edge.tactics.actions if edge.tactics is not None else None
                        edge.child,value,length=expand(True, legal)
                        break
                node=edge.child
            for edge in reversed(path):
                value=-value
                edge.visits+=1
                edge.total+=value
            if collect_metrics:
                depths[len(path)] += 1
                if length is not None:
                    lengths[length] += 1
        except Cancelled:
            interrupted = True
            break
        finally:
            for _ in path:
                board.unmake()
    visits={a:e.visits for a,e in root.items()}
    completed=sum(visits.values())
    if not completed and noise:
        raise Cancelled("No completed training simulation")
    action = final_action(root, rng, final_selection, temperature)
    diagnostics = dict(visits=visits,q_values={a:e.q for a,e in root.items()},
                       probabilities={a:e.prior for a,e in root.items()},
                       simulations=completed,fallback=not completed,
                       inference_seconds=inference,inference_calls=info_calls)
    if collect_metrics:
        visited = sum(count > 0 for count in visits.values())
        diagnostics.update(candidate_mode=candidate_mode, final_selection=final_selection,
                           candidate_count=len(root), root_coverage=visited / len(root),
                           revisited_simulations=completed - visited,
                           tree_depth_distribution=dict(depths), rollout_length_distribution=dict(lengths))
    if tactical_filter:
        diagnostics.update(exact_tactical_decision=False, root_reason=None, root_exact_value=None,
                           root_candidates_before=root_size, in_tree_checks=tree_checks,
                           in_tree_filtered=dict(tactical_nodes), tree_candidates_before=tree_candidates_before,
                           tree_candidate_reduction=tree_reduction,
                           exact_leaf_returns=dict(exact_leaves), terminal_leaves=terminal_leaves,
                           timeout=interrupted and seconds is not None and
                           (cancelled is None or not cancelled.is_set()))
    diagnostics["seconds"] = perf_counter()-started
    return Decision(action, diagnostics)
