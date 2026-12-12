"""Geometric candidate generation, independent of tactics and game legality."""
from functools import cache

from ..core.board import neighbors


@cache
def radius_masks(size):
    return tuple(sum(1 << action for action in group) for group in neighbors(size, 2))


def radius_frontier(board, masks):
    occupied = nearby = 0
    for action, stone in enumerate(board.cells):
        if stone:
            occupied |= 1 << action
            nearby |= masks[action]
    if not occupied:
        center = (board.size - 1) // 2
        nearby = 1 << (center * board.size + center)
    return occupied, nearby


def radius_2(board):
    if board.winner is not None:
        return ()
    occupied, nearby = radius_frontier(board, radius_masks(board.size))
    available = nearby & ~occupied
    actions = []
    while available:
        lowest = available & -available
        actions.append(lowest.bit_length() - 1)
        available ^= lowest
    return tuple(actions)


def full_legal(board):
    return board.legal_actions()


CANDIDATE_GENERATORS = {"full_legal": full_legal, "radius_2": radius_2}


def action_at_rank(available, rank):
    """Map a zero-based uniform rank to the corresponding set bit."""
    offset = 0
    width = 1 << (available.bit_length() - 1).bit_length()
    while width > 1:
        width //= 2
        lower = available & ((1 << width) - 1)
        count = lower.bit_count()
        if rank < count:
            available = lower
        else:
            available >>= width
            offset += width
            rank -= count
    return offset
