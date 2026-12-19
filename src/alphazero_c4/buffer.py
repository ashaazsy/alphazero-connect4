"""Circular replay buffer of (canonical board, MCTS policy, outcome) triples."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np

from .game import COLS, NUM_ACTIONS, ROWS, mirror


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.states = np.zeros((capacity, ROWS, COLS), dtype=np.int8)
        self.pis = np.zeros((capacity, NUM_ACTIONS), dtype=np.float32)
        self.zs = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.pos = 0

    def __len__(self) -> int:
        return self.size

    def add(self, states: np.ndarray, pis: np.ndarray, zs: np.ndarray) -> None:
        n = len(states)
        if n > self.capacity:  # keep only the newest `capacity` examples
            states, pis, zs = states[-self.capacity :], pis[-self.capacity :], zs[-self.capacity :]
            n = self.capacity
        idx = (self.pos + np.arange(n)) % self.capacity
        self.states[idx] = states
        self.pis[idx] = pis
        self.zs[idx] = zs
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Random minibatch; each example is mirrored left/right with probability 1/2
        (Connect Four is symmetric under that reflection)."""
        idx = rng.integers(0, self.size, size=batch_size)
        states, pis, zs = self.states[idx].copy(), self.pis[idx].copy(), self.zs[idx].copy()
        flip = rng.random(batch_size) < 0.5
        states[flip] = mirror(states[flip])
        pis[flip] = mirror(pis[flip])
        return states, pis, zs

    def save(self, path: Path) -> None:
        if self.size < self.capacity:
            states, pis, zs = self.states[: self.size], self.pis[: self.size], self.zs[: self.size]
        else:
            # Store oldest-to-newest so circular order (and newest items if capacity shrinks) is preserved.
            order = np.concatenate([np.arange(self.pos, self.capacity), np.arange(0, self.pos)])
            states, pis, zs = self.states[order], self.pis[order], self.zs[order]
        np.savez_compressed(path, states=states, pis=pis, zs=zs)

    def load(self, path: Path) -> None:
        data = np.load(path)
        states, pis, zs = data["states"], data["pis"], data["zs"]
        n = min(len(states), self.capacity)
        self.states[:n], self.pis[:n], self.zs[:n] = states[-n:], pis[-n:], zs[-n:]
        self.size = n
        self.pos = n % self.capacity
