"""Hyper-parameters for the whole pipeline in one place."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


# NOTE: no `from __future__ import annotations` here on purpose: the CLI relies on
# dataclass field types being real types (int / float / bool / str).
@dataclass
class Config:
    # --- network -----------------------------------------------------------
    channels: int = 64
    num_blocks: int = 5

    # --- MCTS --------------------------------------------------------------
    simulations: int = 100  # MCTS simulations per move during self-play
    c_puct: float = 1.5  # exploration constant in the PUCT rule
    dirichlet_alpha: float = 1.0  # root noise concentration
    dirichlet_eps: float = 0.25  # weight of the root noise
    temperature_moves: int = 10  # sample moves ~ visits for this many plies, then greedy

    # --- self-play ---------------------------------------------------------
    games_per_iter: int = 64
    selfplay_parallel: int = 64  # games searched in lock-step (batched NN inference)

    # --- optimisation ------------------------------------------------------
    iterations: int = 50
    train_steps: int = 200  # SGD steps per iteration
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    buffer_size: int = 100_000
    min_buffer: int = 1_000  # start training once the buffer has this many positions

    # --- gating (candidate vs. current best) --------------------------------
    gating: bool = True
    arena_games: int = 30
    arena_simulations: int = 50
    arena_temp_moves: int = 4
    win_threshold: float = 0.55  # score (win=1, draw=.5) needed to replace best

    # --- evaluation against fixed baselines ----------------------------------
    eval_every: int = 5
    eval_games: int = 20
    eval_simulations: int = 100
    eval_minimax_depth: int = 4

    # --- misc --------------------------------------------------------------
    snapshot_every: int = 5  # keep iter_XXX.pt copies of the best net
    seed: int = 0
    device: str = "auto"  # auto (cuda else cpu) | cpu | cuda | mps
    out_dir: str = "runs/default"
    resume: bool = False

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))
