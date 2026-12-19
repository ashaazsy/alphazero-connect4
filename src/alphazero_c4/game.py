"""Connect Four rules on a *canonical* board.

The board is a ``(6, 7)`` int8 array (row 0 is the top). It is always stored from
the point of view of the player about to move: ``+1`` are the mover's discs and
``-1`` are the opponent's. :meth:`Connect4.step` therefore returns the successor
position negated, so the next player again sees their own discs as ``+1``. This
removes any "whose turn is it" bookkeeping from MCTS and from the network input.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

ROWS = 6
COLS = 7
NUM_ACTIONS = COLS


class Connect4:
    ROWS = ROWS
    COLS = COLS
    NUM_ACTIONS = NUM_ACTIONS

    @staticmethod
    def initial_board() -> np.ndarray:
        return np.zeros((ROWS, COLS), dtype=np.int8)

    @staticmethod
    def legal_moves(board: np.ndarray) -> np.ndarray:
        """Boolean mask of length 7: columns that are not full."""
        return board[0] == 0

    @staticmethod
    def step(board: np.ndarray, action: int) -> Tuple[np.ndarray, Optional[float]]:
        """Drop a disc for the player to move.

        Returns ``(next_board, value)`` where ``next_board`` is canonical for the
        *next* player and ``value`` is the game outcome from the point of view of
        that next player: ``None`` if the game continues, ``-1.0`` if the move just
        played won the game, ``0.0`` for a draw.
        """
        if board[0, action] != 0:
            raise ValueError(f"column {action} is full")
        b = board.copy()
        row = int(np.nonzero(b[:, action] == 0)[0].max())  # lowest empty cell
        b[row, action] = 1
        if _is_win(b, row, action):
            return -b, -1.0
        if not (b[0] == 0).any():
            return -b, 0.0
        return -b, None


def _is_win(b: np.ndarray, r: int, c: int) -> bool:
    """Does the disc just placed at (r, c) (value +1) complete four in a row?"""
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for sign in (1, -1):
            rr, cc = r + sign * dr, c + sign * dc
            while 0 <= rr < ROWS and 0 <= cc < COLS and b[rr, cc] == 1:
                n += 1
                rr += sign * dr
                cc += sign * dc
        if n >= 4:
            return True
    return False


def encode(boards: np.ndarray) -> np.ndarray:
    """Canonical boards ``(B, 6, 7)`` -> network input ``(B, 3, 6, 7)`` float32.

    Planes: own discs, opponent discs, and the cells where a disc would land if
    dropped now (a cheap, useful "legal move" feature).
    """
    boards = np.asarray(boards)
    if boards.ndim == 2:
        boards = boards[None]
    own = boards == 1
    opp = boards == -1
    empty = boards == 0
    supported = np.ones_like(empty)
    supported[:, :-1, :] = ~empty[:, 1:, :]
    playable = empty & supported
    return np.stack([own, opp, playable], axis=1).astype(np.float32)


def mirror(x: np.ndarray) -> np.ndarray:
    """Left/right mirror along the last axis (board columns or policy vector)."""
    return x[..., ::-1]


def render(board: np.ndarray, sign: int = 1) -> str:
    """ASCII rendering. ``sign=+1`` shows canonical +1 as ``X``; ``-1`` swaps colours."""
    symbols = {1: "X", -1: "O", 0: "."}
    lines = []
    for r in range(ROWS):
        lines.append(" ".join(symbols[int(v) * sign] for v in board[r]))
    lines.append("-" * (2 * COLS - 1))
    lines.append(" ".join(str(c + 1) for c in range(COLS)))
    return "\n".join(lines)
