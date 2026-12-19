"""Self-play data generation: MCTS-guided games played by the current network."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .config import Config
from .game import NUM_ACTIONS, Connect4
from .mcts import Evaluator, Node, run_mcts


@dataclass
class SelfPlayStats:
    games: int = 0
    examples: int = 0
    first_player_wins: int = 0
    second_player_wins: int = 0
    draws: int = 0
    seconds: float = 0.0

    @property
    def avg_length(self) -> float:
        return self.examples / max(self.games, 1)


def _choose_action(counts: np.ndarray, move_number: int, temp_moves: int, rng) -> int:
    if move_number < temp_moves:  # temperature 1: sample proportionally to visits
        return int(rng.choice(NUM_ACTIONS, p=counts / counts.sum()))
    return int(rng.choice(np.flatnonzero(counts == counts.max())))  # temperature -> 0


def _play_chunk(
    evaluator: Evaluator, cfg: Config, n: int, rng: np.random.Generator, stats: SelfPlayStats
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    boards = [Connect4.initial_board() for _ in range(n)]
    history: List[List[Tuple[np.ndarray, np.ndarray]]] = [[] for _ in range(n)]
    active = list(range(n))
    states: List[np.ndarray] = []
    pis: List[np.ndarray] = []
    zs: List[float] = []
    move_number = 0

    while active:
        roots = [Node(state=boards[i]) for i in active]
        run_mcts(
            roots,
            evaluator,
            cfg.simulations,
            cfg.c_puct,
            dirichlet_alpha=cfg.dirichlet_alpha,
            dirichlet_eps=cfg.dirichlet_eps,
            rng=rng,
        )
        still_active = []
        for i, root in zip(active, roots):
            counts = root.visit_counts()
            history[i].append((boards[i], (counts / counts.sum()).astype(np.float32)))
            action = _choose_action(counts, move_number, cfg.temperature_moves, rng)
            nxt, value = Connect4.step(boards[i], action)
            if value is None:
                boards[i] = nxt
                still_active.append(i)
                continue

            # Game over. The player who made the last move wins iff value == -1;
            # the outcome for the player to move at ply t alternates backwards.
            length = len(history[i])
            last_mover_result = 1.0 if value == -1.0 else 0.0
            for t, (s, pi) in enumerate(history[i]):
                sign = 1.0 if (length - 1 - t) % 2 == 0 else -1.0
                states.append(s)
                pis.append(pi)
                zs.append(last_mover_result * sign)
            stats.games += 1
            stats.examples += length
            if last_mover_result == 0.0:
                stats.draws += 1
            elif (length - 1) % 2 == 0:
                stats.first_player_wins += 1
            else:
                stats.second_player_wins += 1
        active = still_active
        move_number += 1
    return states, pis, zs


def self_play(
    evaluator: Evaluator, cfg: Config, num_games: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, SelfPlayStats]:
    """Play ``num_games`` self-play games (in lock-step chunks of ``selfplay_parallel``).

    Returns stacked ``states (N,6,7) int8``, ``pis (N,7) float32``, ``zs (N,) float32``
    where ``z`` is the final outcome from the viewpoint of the player to move.
    """
    stats = SelfPlayStats()
    t0 = time.time()
    all_s: List[np.ndarray] = []
    all_p: List[np.ndarray] = []
    all_z: List[float] = []
    remaining = num_games
    while remaining > 0:
        n = min(cfg.selfplay_parallel, remaining)
        s, p, z = _play_chunk(evaluator, cfg, n, rng, stats)
        all_s += s
        all_p += p
        all_z += z
        remaining -= n
    stats.seconds = time.time() - t0
    return (
        np.stack(all_s).astype(np.int8),
        np.stack(all_p).astype(np.float32),
        np.asarray(all_z, dtype=np.float32),
        stats,
    )
