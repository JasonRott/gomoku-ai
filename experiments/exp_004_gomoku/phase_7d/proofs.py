"""Proof certificates keep exact outcomes separate from PUCT mean returns."""

from dataclasses import dataclass
from time import perf_counter

from ..phase_4b.rollouts import actions_in, five_windows, win_mask
from ..phase_4c.filtering import MUST_BLOCK
from ..phase_5.formal_audit import windows
from ..phase_5.search_effectiveness.solver import supports


@dataclass(frozen=True)
class Proof:
    value: int
    source: str
    children: tuple = ()

    @property
    def move(self):
        return min(self.children, key=lambda entry:entry[1].value)[0] if self.children else None


class Solved:
    def __init__(self, state, *, capture=False):
        self.legal = len(state.legal_actions())
        self.nodes = {}
        self.edges = {}
        self.witnesses = {} if capture else None

    @staticmethod
    def make_leaf(value, source):
        return Proof(int(value), source)

    def backup(self, path, leaf):
        for depth in reversed(range(len(path))):
            node, index = path[depth]
            key = id(node)
            edge = self.edges.setdefault(key, {})
            edge[index] = leaf
            proof = None
            action = int(node.legal[index])
            if leaf.value == -1:
                proof = Proof(1, "choice", ((action, leaf),))
            elif len(node.legal) == 1 and node.tactics and node.tactics.reason == MUST_BLOCK:
                proof = Proof(-leaf.value, "forced", ((action, leaf),))
            elif len(edge) == len(node.legal) == self.legal - depth:
                covered = tuple((int(node.legal[i]), p) for i,p in sorted(edge.items()))
                proof = Proof(max(-p.value for _,p in covered), "complete", covered)
            if proof is None:
                break
            if self.witnesses is not None and key not in self.nodes:
                prefix = tuple(int(parent.legal[i]) for parent,i in path[:depth])
                self.witnesses[key] = prefix,proof
            leaf = self.nodes.setdefault(key,proof)


def verify(state, proof):
    """Walk certificates with an independent full-board five-window enumerator."""
    axes,_ = windows(state.size)

    def points(cells, color):
        found = set()
        for axis in axes:
            line = tuple(cells[a] for a in axis)
            if line.count(color) == 4 and line.count(0) == 1:
                found.add(axis[line.index(0)])
        return found

    def walk(cells, side, certificate):
        terminal = next((cells[axis[0]] for axis in axes
                         if cells[axis[0]] and all(cells[a] == cells[axis[0]] for a in axis)), None)
        legal = {a for a,s in enumerate(cells) if s == 0}
        if terminal is not None or not legal:
            return certificate.source == "terminal" and certificate.value == (terminal or 0)*side
        own,enemy = points(cells,side),points(cells,-side)
        if certificate.source == "exact":
            return (certificate.value == 1 and bool(own) or
                    certificate.value == -1 and not own and len(enemy) >= 2)
        actions = {a for a,_ in certificate.children}
        if not actions or not actions <= legal or len(actions) != len(certificate.children):
            return False
        if certificate.source == "choice":
            if len(actions) != 1 or certificate.value != 1:
                return False
        elif certificate.source == "forced":
            if own or len(enemy) != 1 or actions != enemy:
                return False
        elif certificate.source == "complete":
            if actions != legal:
                return False
        else:
            return False
        results = []
        for a,p in certificate.children:
            changed = cells[:a]+(side,)+cells[a+1:]
            if not walk(changed,-side,p):
                return False
            results.append(-p.value)
        return certificate.value == max(results)

    return walk(tuple(state.cells), state.player, proof)


def vcf(state, *, seconds=.3, nodes=800, depth=9, cancelled=None):
    """Root-only continuous fours, sound but deliberately incomplete."""
    if state.size != 15 or state.winner is not None or depth < 1 or nodes < 1 or seconds <= 0:
        raise ValueError("VCF requires a live 15×15 board and positive limits")
    start = perf_counter()
    deadline = start+seconds
    windows_ = five_windows(state.size)
    full = (1 << (state.size**2))-1
    count = 0
    exhausted = False
    own = sum(1 << a for a,s in enumerate(state.cells) if s == state.player)
    enemy = sum(1 << a for a,s in enumerate(state.cells) if s == -state.player)

    def available():
        nonlocal exhausted
        if perf_counter() >= deadline or count >= nodes or (cancelled is not None and cancelled.is_set()):
            exhausted = True
        return not exhausted

    def attack(own, enemy, left):
        nonlocal count
        if not available() or left < 1:
            return None
        empty = full ^ (own | enemy)
        wins = win_mask(own,empty,windows_)
        if wins:
            return Proof(1,"choice",((next(actions_in(wins)),Proof(-1,"terminal")),))
        attacks = win_mask(enemy,empty,windows_)
        if left < 3 or attacks.bit_count() > 1:
            return None
        pool = supports(own,empty,3) & (attacks or empty)
        for move in actions_in(pool):
            if not available():
                break
            count += 1
            bit = 1 << move
            after = empty ^ bit
            board = own | bit
            # A defender with an immediate counter-win can ignore the threat.
            if win_mask(enemy,after,windows_):
                continue
            threats = win_mask(board,after,windows_)
            if threats.bit_count() >= 2:
                return Proof(1,"choice",((move,Proof(-1,"exact")),))
            if threats:
                next_proof = attack(board,enemy | threats,left-2)
                if next_proof is not None:
                    block = threats.bit_length()-1
                    forced = Proof(-1,"forced",((block,next_proof),))
                    return Proof(1,"choice",((move,forced),))
        return None

    proof = attack(own,enemy,depth)
    return proof, dict(nodes=count, seconds=perf_counter()-start, exhausted=exhausted, depth_limit=depth)
