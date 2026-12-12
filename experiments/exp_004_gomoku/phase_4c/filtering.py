"""One-node Freestyle Gomoku proofs using all empty intersections."""
from ..phase_4.mcts import NodeTactics
from ..phase_4b.rollouts import actions_in, five_windows, win_mask

WIN_NOW = "immediate_win"
MUST_BLOCK = "unique_defense"
FORCED_LOSS = "multiple_threats"


def winning_actions(state):
    """Complete immediate winning points for the current player and the opponent."""
    black = white = 0
    for action, stone in enumerate(state.cells):
        if stone == 1:
            black |= 1 << action
        elif stone == -1:
            white |= 1 << action
    empty = ((1 << (state.size * state.size)) - 1) ^ (black | white)
    return winning_actions_from_masks(state.size, state.player, black, white, empty)


def winning_actions_from_masks(size, player, black, white, empty):
    own, other = (black, white) if player == 1 else (white, black)
    windows = five_windows(size)
    return tuple(actions_in(win_mask(own, empty, windows))), tuple(actions_in(win_mask(other, empty, windows)))


def tactical_filter(board, candidates):
    wins, attacks = winning_actions(board)
    return classify(wins, attacks, candidates)


def classify(wins, attacks, candidates):
    if wins:
        return NodeTactics(wins, WIN_NOW, 1.)
    if len(attacks) == 1:
        return NodeTactics(attacks, MUST_BLOCK)
    if attacks:
        return NodeTactics(attacks, FORCED_LOSS, -1.)
    return NodeTactics(candidates)
