# Training guide

## Quick check

Confirm the full pipeline works before starting a long run:

```bash
uv run az-c4 train --iterations 2 --games-per-iter 8 --simulations 20 \
    --train-steps 10 --min-buffer 100 --arena-games 4 --eval-every 0 \
    --out-dir runs/smoke
```

This tests the setup only. The resulting agent will be weak.

## Full run

```bash
uv run az-c4 train --iterations 40 --out-dir runs/main
```

The recorded 40-iteration run took 20 minutes of compute on an Apple Silicon CPU.

Use a new `--out-dir` for each new run. Starting again in an existing folder without
`--resume` overwrites its checkpoints and appends to its `metrics.jsonl`.

## Resuming

```bash
uv run az-c4 train --iterations 80 --out-dir runs/main --resume
```

- `--iterations` is the **total**, not the number to add.
- Pass any non-default settings again. They are not read back from `config.json`.
- Weights, optimiser state and the replay buffer are restored. The random generator is not,
  so a resumed run differs from an uninterrupted one.
- An interrupted iteration is lost and starts again.

## Output

| File in `runs/<name>/` | Contents |
|---|---|
| `config.json` | Settings of the most recent start |
| `metrics.jsonl` | One JSON record per iteration |
| `checkpoints/best.pt` | Best network, used by `eval` and `play` |
| `checkpoints/latest.pt` | Full training state, used only by `--resume` |
| `checkpoints/iter_XXX.pt` | Best network at every 5th iteration, if the candidate was accepted then |
| `checkpoints/buffer.npz` | Replay buffer |

Plot any run with:

```bash
uv run --with matplotlib python scripts/plot_metrics.py runs/main/metrics.jsonl runs/main/plots
```

## Hyperparameters

Each setting is also a flag: `batch_size` becomes `--batch-size`.

| Setting | Default | Meaning |
|---|---|---|
| `channels` | 64 | Width of the network |
| `num_blocks` | 5 | Residual blocks |
| `simulations` | 100 | Searches per self-play move |
| `c_puct` | 1.5 | Exploration strength in PUCT |
| `dirichlet_alpha` | 1.0 | Shape of the root noise |
| `dirichlet_eps` | 0.25 | Weight of the root noise |
| `temperature_moves` | 10 | Plies sampled before playing greedily |
| `games_per_iter` | 64 | Self-play games per iteration |
| `selfplay_parallel` | 64 | Games searched together in one batch |
| `iterations` | 50 | Total iterations |
| `train_steps` | 200 | Gradient steps per iteration |
| `batch_size` | 128 | Positions per gradient step |
| `lr` | 0.001 | Learning rate |
| `weight_decay` | 0.0001 | AdamW weight decay |
| `buffer_size` | 100000 | Maximum stored positions |
| `min_buffer` | 1000 | Positions needed before training starts |
| `gating` | on | Require candidates to beat the best network |
| `arena_games` | 30 | Games per gating match |
| `arena_simulations` | 50 | Searches per arena move |
| `arena_temp_moves` | 4 | Sampled plies in arena games |
| `win_threshold` | 0.55 | Score needed for promotion |
| `eval_every` | 5 | Iterations between evaluations (0 disables) |
| `eval_games` | 20 | Games per evaluation opponent |
| `eval_simulations` | 100 | Searches per evaluation move |
| `eval_minimax_depth` | 4 | Depth of the minimax opponent |
| `snapshot_every` | 5 | Iterations between snapshots (0 disables) |
| `seed` | 0 | Random seed |
| `device` | auto | `auto`, `cpu`, `cuda` or `mps` |
| `out_dir` | `runs/default` | Output folder |
| `resume` | off | Continue from `latest.pt` |

## What to try

These are starting points, not tested recommendations.

| Situation | Try |
|---|---|
| Iterations are too slow | Fewer `simulations`, `games_per_iter` or `arena_games` |
| Most candidates are rejected | More `arena_games` for a less noisy decision, a lower `lr`, or `--no-gating` |
| Strength has levelled off | More `simulations` or `games_per_iter`, then a larger network |
| Self-play games look alike | Higher `temperature_moves` or `dirichlet_eps` |
| A GPU is underused | Higher `selfplay_parallel`, with `games_per_iter` at least as high |

## Troubleshooting

- **`Fatal Python error: Aborted` when importing torch:** this happened when running inside a
  restricted sandbox on macOS. Run the command in a normal terminal.
- **A changed network size fails on `--resume`:** the saved weights must match `channels` and
  `num_blocks`. Start a new run instead.
- **`eval` or `play` fails on `latest.pt`:** use `best.pt` or an `iter_XXX.pt` file.

Only load checkpoints you trust. PyTorch checkpoints are loaded with `weights_only=False`,
which can run code embedded in a malicious file.
