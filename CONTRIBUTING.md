# Contributing

## Setup

You need Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ashaazsy/alphazero-connect4.git
cd alphazero-connect4
uv sync --extra dev
uv run pytest
```

## Tests

| File | Covers |
|---|---|
| `tests/test_game.py` | Rules, win and draw detection, encoding, mirroring |
| `tests/test_mcts.py` | Finding wins, blocking threats, visit counts, batching, root noise |
| `tests/test_pipeline.py` | Network, buffer, self-play targets, minimax, CLI, training and resume |

## Making a change

1. Create a branch and keep the change focused.
2. Add or update a test for any change in behaviour.
3. Run `uv run pytest`.
4. Open a pull request that says what changed and why.

If a change affects playing strength, include before-and-after `az-c4 eval` results with the
same games, simulations and opponents. If it adds or renames a setting, update
[docs/TRAINING.md](docs/TRAINING.md).

## Conventions to preserve

- The player to move is always `+1` on the board.
- Values are always from the viewpoint of the player to move.
- `config.py` must not use `from __future__ import annotations`, because the CLI reads the
  real field types.

## Ideas

- Reuse the search tree between moves.
- Compare the agent with a perfect Connect Four solver.
- Repeat training over several seeds and report the spread.
- Compare training with and without gating.
- Add a browser interface.
