# AlphaZero for Connect Four

A from-scratch implementation of DeepMind's AlphaZero self-play reinforcement-learning
algorithm, applied to Connect Four. The agent starts with **no game knowledge beyond
the rules** and improves purely by playing against itself.

## Results

After 40 training iterations (2,560 self-play games, about 20 minutes on an Apple Silicon
CPU), the best network was evaluated with 200 MCTS simulations per move. Each opponent played
200 games, 40 for each of five random seeds:

| Opponent | Wins | Draws | Losses | Score |
|---|---|---|---|---|
| Random player | 200 | 0 | 0 | 1.000 |
| Minimax (alpha-beta), depth 4 | 177 | 11 | 12 | 0.913 |
| Minimax (alpha-beta), depth 6 | 153 | 16 | 31 | 0.805 |
| Its own iteration-5 checkpoint | 195 | 0 | 5 | 0.975 |

Score counts a win as 1 and a draw as 0.5. Trained checkpoints are not included in the
repository; use the commands under [Usage](#usage) to train your own.

![Evaluation scores during training](docs/images/evaluation.png)

## Documentation

| Guide | Contents |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, network and design decisions |
| [Algorithm](docs/ALGORITHM.md) | Search, self-play, loss, and differences from AlphaZero |
| [Training](docs/TRAINING.md) | Running, resuming, all settings and troubleshooting |
| [Results](docs/RESULTS.md) | Full results, charts and limitations |
| [Python usage](docs/API.md) | Using the search, players and trainer from code |
| [Contributing](CONTRIBUTING.md) | Setup, tests and conventions |

## Components

| Piece | Where | What it does |
|---|---|---|
| Game rules | `game.py` | Connect Four on a *canonical* board (player to move is always `+1`), win/draw detection, network input encoding, left/right mirror symmetry |
| ResNet policy/value net | `network.py` | Conv stem + residual tower + policy head (7 logits) and value head (tanh scalar) |
| MCTS with PUCT | `mcts.py` | `Q + c_puct·P·√N / (1+n)` selection, Dirichlet root noise, terminal-state handling, many trees advanced in lock-step so NN calls are **batched** |
| Self-play | `selfplay.py` | MCTS-guided games; visit-count distributions become policy targets, final result becomes the value target; temperature schedule |
| Replay buffer | `buffer.py` | Circular buffer with random left/right mirroring augmentation |
| Training loop | `train.py` | self-play → SGD on `CE(π, p) + MSE(z, v)` → arena **gating** (candidate must score ≥ 55 % vs. current best) → periodic evaluation → checkpoint/resume |
| Baselines & arena | `players.py`, `minimax.py` | Random player, depth-limited alpha-beta (bitboards), batched match runner |
| CLI | `cli.py`, `play.py` | `train`, `eval`, `play` |

## Setup

```bash
uv sync --extra dev      # or: pip install -e ".[dev]"
uv run pytest            # 27 tests
```

## Usage

```bash
# Train (CPU by default; use --device cuda if you have a GPU). Every field in config.py is a flag.
uv run az-c4 train --iterations 40 --out-dir runs/main

# Resume an interrupted run
uv run az-c4 train --iterations 80 --out-dir runs/main --resume

# Evaluate a checkpoint against baselines (or another checkpoint)
uv run az-c4 eval --checkpoint runs/main/checkpoints/best.pt \
    --opponent random minimax:4 minimax:6 checkpoint:runs/main/checkpoints/iter_005.pt \
    --games 40 --simulations 200

# Play against it in the terminal (you are X and move first; add --ai-first to flip)
uv run az-c4 play --checkpoint runs/main/checkpoints/best.pt --simulations 400
```

Run output (`runs/<name>/`): `config.json`, `metrics.jsonl` (one JSON record per iteration:
self-play stats, losses, arena score, baseline evals), `checkpoints/{best,latest,iter_XXX}.pt`,
`checkpoints/buffer.npz`.

## How the algorithm works

1. **Search.** For each move, MCTS runs `simulations` simulations. Each simulation descends
   the tree with PUCT, expands a leaf using the network's prior `P` over legal moves, and
   backs up the network's value `v` (negated at every ply, since players alternate).
   Terminal positions use the exact game result instead of the network.
2. **Self-play.** The root visit distribution `π ∝ N(s,a)` is the (improved) policy target.
   Moves are sampled from `π` for the first `temperature_moves` plies and chosen greedily
   afterwards; Dirichlet noise at the root keeps exploration alive. When a game ends, every
   position gets the outcome `z ∈ {-1, 0, +1}` from the viewpoint of its player to move.
3. **Learning.** The network is trained to match `π` (policy) and `z` (value) on mini-batches
   from the replay buffer. A better network makes MCTS stronger, which produces better
   targets next iteration: policy iteration with a search-based improvement operator.
4. **Gating.** The newly trained candidate plays the current best in an arena (both colours,
   MCTS without noise). Only if it reaches the win-rate threshold does it become the
   self-play generator, which stabilises the loop. Disable with `--no-gating` to get the
   original AlphaZero behaviour (always use the latest network).

## Design notes

* **Canonical board** — everything is from the mover's perspective, so the network never
  needs to be told whose turn it is, and values simply flip sign between parent and child.
* **Batched lock-step MCTS** — `selfplay_parallel` games each advance one simulation per
  round; leaves from all games are evaluated in one forward pass.
* **Symmetry augmentation** — mirrored positions share the same value and a mirrored policy.
* **Not (yet) included**: tree reuse between moves, playout-cap randomisation, a perfect
  solver for evaluation (a depth-limited minimax is used as the fixed benchmark).
