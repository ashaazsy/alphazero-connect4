"""Depth-limited negamax / alpha-beta on bitboards.

Used only as a fixed-strength baseline opponent for evaluating the learned agent.
Layout: 7 bits per column (6 cells + 1 sentinel), bit index = col * 7 + height
(height 0 = bottom row).
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .game import COLS, ROWS

H = ROWS + 1
ORDER = (3, 2, 4, 1, 5, 0, 6)  # centre-first move ordering
BOTTOM = [1 << (c * H) for c in range(COLS)]
TOP = [1 << (c * H + ROWS - 1) for c in range(COLS)]
COLMASK = [((1 << ROWS) - 1) << (c * H) for c in range(COLS)]
WIN_SCORE = 1000
INF = 10**9


def to_bitboards(board: np.ndarray) -> Tuple[int, int, int]:
    """Canonical board -> (current player's discs, all discs, number of discs)."""
    cur = mask = n = 0
    for r in range(ROWS):
        for c in range(COLS):
            v = int(board[r, c])
            if v:
                bit = 1 << (c * H + (ROWS - 1 - r))
                mask |= bit
                n += 1
                if v == 1:
                    cur |= bit
    return cur, mask, n


def _is_win(bb: int) -> bool:
    for s in (1, H, H - 1, H + 1):
        m = bb & (bb >> s)
        if m & (m >> (2 * s)):
            return True
    return False


def _negamax(cur: int, mask: int, nb: int, depth: int, alpha: int, beta: int) -> int:
    if nb == ROWS * COLS or depth == 0:
        return 0
    moves: List[int] = []
    for c in ORDER:
        if not mask & TOP[c]:
            piece = (mask + BOTTOM[c]) & COLMASK[c]
            if _is_win(cur | piece):
                return WIN_SCORE - nb  # faster wins score higher
            moves.append(piece)
    best = -INF
    for piece in moves:
        score = -_negamax(cur ^ mask, mask | piece, nb + 1, depth - 1, -beta, -alpha)
        if score > best:
            best = score
            if best > alpha:
                alpha = best
                if alpha >= beta:
                    break
    return best


def move_scores(board: np.ndarray, depth: int) -> np.ndarray:
    """Exact depth-limited score of every legal column (illegal = -inf)."""
    cur, mask, nb = to_bitboards(board)
    scores = np.full(COLS, -np.inf)
    for c in range(COLS):
        if mask & TOP[c]:
            continue
        piece = (mask + BOTTOM[c]) & COLMASK[c]
        if _is_win(cur | piece):
            scores[c] = WIN_SCORE - nb
        else:
            scores[c] = -_negamax(cur ^ mask, mask | piece, nb + 1, depth - 1, -INF, INF)
    return scores
