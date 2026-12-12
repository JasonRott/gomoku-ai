"""Independent tactical references and fixed legal openings."""
from functools import cache

from ..core.board import Board, wins_at
from ..phase_4b.pilot import interleave, positions as prior_positions

SPACED = [(0,0), (2,4), (4,2), (10,10)]
OPEN_THREE = [(7,6), (7,7), (7,8)]
WITNESS = 110  # (7,5), making an open four together with OPEN_THREE
BAD_MOVES = (1, 35, 63, 128, 97, 161)
THREAT_CASES = ("quiet_black_allows_fork", "quiet_white_allows_fork")


def positions():
    return {
        **prior_positions(),
        "white_wins_despite_boundary_threat": interleave(
            [(0,0),(1,0),(2,0),(3,0),(13,13)], [(4,10),(5,9),(7,7),(8,6)]),
        "white_two_opponent_wins": interleave(
            [(0,3),(0,4),(0,5),(0,6),(12,12)], [(14,1),(11,2),(9,13),(7,5)]),
        "quiet_black_allows_fork": interleave(SPACED, [*OPEN_THREE, (12,3)]),
        "quiet_white_allows_fork": interleave([*OPEN_THREE, (12,3), (14,12)], SPACED),
        "quiet_black_creates_fork": interleave([*OPEN_THREE, (12,3)], SPACED),
    }


def reference_wins(state):
    """Scan the complete legal set using ray counting, independent of the bit masks."""
    legal = state.legal_actions()
    return tuple(tuple(a for a in legal if wins_at(state.cells, state.size, a, side))
                 for side in (state.player, -state.player))


@cache
def reference(name, state):
    wins, attacks = reference_wins(state)
    blocks = attacks if not wins and len(attacks) == 1 else ()
    loses = set()
    creates_fork = ()
    if attacks:
        # A nonwinning move can only remove the opponent winning point it occupies.
        loses.update(a for a in state.legal_actions() if a not in wins and len(attacks) > int(a in attacks))
    if name in THREAT_CASES:
        assert not (wins or attacks)
        for action in BAD_MOVES:
            board = Board.from_snapshot(state)
            board.make(action)
            assert board.winner is None and not reference_wins(board)[0]
            assert WITNESS in board.legal_actions()
            board.make(WITNESS)
            counter, fork = reference_wins(board)
            assert board.winner is None and not counter and len(fork) >= 2
            loses.add(action)
    if name == "quiet_black_creates_fork":
        assert not (wins or attacks)
        result = []
        for action in state.legal_actions():
            board = Board.from_snapshot(state)
            board.make(action)
            counter, fork = reference_wins(board)
            if not counter and len(fork) >= 2:
                result.append(action)
        assert WITNESS in result
        creates_fork = tuple(result)
    return wins, attacks, blocks, tuple(sorted(loses)), creates_fork
