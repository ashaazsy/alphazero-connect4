"""Players with a common batched interface, plus a head-to-head match runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .game import Connect4
from .mcts import Evaluator, Node, run_mcts
from .minimax import move_scores


class RandomPlayer:
    name = "random"

    def __init__(self, rng: Optional[np.random.Generator] = None):
        self.rng = rng or np.random.default_rng()

    def act(self, boards: Sequence[np.ndarray], move_numbers: Sequence[int]) -> List[int]:
        return [int(self.rng.choice(np.nonzero(Connect4.legal_moves(b))[0])) for b in boards]


class MinimaxPlayer:
    """Depth-limited alpha-beta player; ties between best moves are broken randomly."""

    def __init__(self, depth: int, rng: Optional[np.random.Generator] = None):
        self.depth = depth
        self.name = f"minimax-{depth}"
        self.rng = rng or np.random.default_rng()

    def act(self, boards: Sequence[np.ndarray], move_numbers: Sequence[int]) -> List[int]:
        actions = []
        for b in boards:
            scores = move_scores(b, self.depth)
            best = np.flatnonzero(scores == scores.max())
            actions.append(int(self.rng.choice(best)))
        return actions


class MCTSPlayer:
    """Plays the most-visited move; samples ~ visits for the first ``temperature_moves`` plies."""

    def __init__(
        self,
        evaluator: Evaluator,
        simulations: int,
        c_puct: float = 1.5,
        temperature_moves: int = 0,
        rng: Optional[np.random.Generator] = None,
        name: str = "mcts",
    ):
        self.evaluator = evaluator
        self.simulations = simulations
        self.c_puct = c_puct
        self.temperature_moves = temperature_moves
        self.rng = rng or np.random.default_rng()
        self.name = name

    def search(self, boards: Sequence[np.ndarray]) -> List[Node]:
        roots = [Node(state=b) for b in boards]
        run_mcts(roots, self.evaluator, self.simulations, self.c_puct, rng=self.rng)
        return roots

    def act(self, boards: Sequence[np.ndarray], move_numbers: Sequence[int]) -> List[int]:
        roots = self.search(boards)
        return [self.pick(root.visit_counts(), mn) for root, mn in zip(roots, move_numbers)]

    def pick(self, counts: np.ndarray, move_number: int) -> int:
        if move_number < self.temperature_moves:
            return int(self.rng.choice(len(counts), p=counts / counts.sum()))
        return int(self.rng.choice(np.flatnonzero(counts == counts.max())))


@dataclass
class MatchResult:
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        """Win = 1, draw = 0.5, from player 1's perspective."""
        return (self.wins + 0.5 * self.draws) / max(self.games, 1)

    def __str__(self) -> str:
        return f"W{self.wins}/D{self.draws}/L{self.losses} (score {self.score:.3f})"


def play_match(player1, player2, num_games: int) -> MatchResult:
    """Play ``num_games`` games in lock-step (so MCTS players can batch inference).

    Games alternate who moves first. Results are from ``player1``'s perspective.
    """
    boards = [Connect4.initial_board() for _ in range(num_games)]
    p1_to_move = [i % 2 == 0 for i in range(num_games)]
    move_no = [0] * num_games
    active = list(range(num_games))
    result = MatchResult()

    while active:
        groups = (
            (player1, [i for i in active if p1_to_move[i]]),
            (player2, [i for i in active if not p1_to_move[i]]),
        )
        finished = set()
        for player, idx in groups:
            if not idx:
                continue
            actions = player.act([boards[i] for i in idx], [move_no[i] for i in idx])
            for i, a in zip(idx, actions):
                nxt, value = Connect4.step(boards[i], a)
                move_no[i] += 1
                if value is None:
                    boards[i] = nxt
                    p1_to_move[i] = not p1_to_move[i]
                else:
                    finished.add(i)
                    if value == 0.0:
                        result.draws += 1
                    elif p1_to_move[i]:  # mover won
                        result.wins += 1
                    else:
                        result.losses += 1
        active = [i for i in active if i not in finished]
    return result
