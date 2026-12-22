# Architecture

How the code is organised and how data moves through it. For the maths, see
[ALGORITHM.md](ALGORITHM.md).

## Training loop

```mermaid
flowchart LR
    best["Best network"] --> sp["Self-play<br/>MCTS + root noise"]
    sp -->|"(state, π, z)"| buf["Replay buffer"]
    buf -->|"mirrored mini-batches"| train["Train candidate"]
    train --> arena{"Arena score<br/>≥ 0.55?"}
    arena -->|"yes: promote"| best
    arena -->|"no: roll back"| best
    best -.->|"every 5 iterations"| eval["Evaluate vs<br/>random and minimax"]
```

`Trainer.run` in `train.py` drives this loop and writes metrics and checkpoints at the
end of each iteration.

## Modules

All modules are in `src/alphazero_c4/`.

| Module | Responsibility | Main names |
|---|---|---|
| `game.py` | Rules, network input encoding, symmetry, rendering | `Connect4`, `encode`, `mirror`, `render` |
| `network.py` | Network, batched inference, model files | `PolicyValueNet`, `NetEvaluator`, `save_model`, `load_model` |
| `mcts.py` | Tree search | `Node`, `run_mcts`, `search` |
| `selfplay.py` | Generates training examples | `self_play`, `SelfPlayStats` |
| `buffer.py` | Stores and samples examples | `ReplayBuffer` |
| `train.py` | Training, gating, evaluation, resume | `Trainer` |
| `minimax.py` | Alpha-beta baseline on bitboards | `move_scores` |
| `players.py` | Common player interface and matches | `RandomPlayer`, `MinimaxPlayer`, `MCTSPlayer`, `play_match` |
| `play.py` | Human vs agent in the terminal | `play_human` |
| `config.py` | All training hyperparameters | `Config` |
| `cli.py` | The `az-c4` command | `main` |

`mcts.py` does not depend on PyTorch. It accepts any function that maps a batch of boards
to `(logits, values)`, which is why most search tests can use a simple uniform evaluator.

## Network

```mermaid
flowchart TD
    input["Input: 3 × 6 × 7"] --> stem["3×3 conv, 64 channels<br/>BatchNorm, ReLU"]
    stem --> tower["5 residual blocks<br/>2 × (3×3 conv + BatchNorm) + skip"]
    tower --> pc["Policy: 1×1 conv, 2 channels<br/>BatchNorm, ReLU"]
    tower --> vc["Value: 1×1 conv, 1 channel<br/>BatchNorm, ReLU"]
    pc --> pf["Linear → 7 logits"]
    vc --> vf["Linear → 64, ReLU<br/>Linear → 1, tanh"]
```

The default network has 375,386 trainable parameters. The three input planes are:

1. the discs of the player to move
2. the opponent's discs
3. the cells where a disc would land if dropped now

## Key design decisions

**Canonical board.** A board is a 6 × 7 `int8` array in which the player to move is always
`+1`. `Connect4.step` negates the board after each move. The network never needs a
"whose turn" input, and values change sign between parent and child.

**Lock-step search.** Python tree search is limited by the cost of one network call per
simulation. Here, many games each select one leaf, and all leaves are evaluated in a single
forward pass. Batching across games rather than within one tree means no virtual loss is needed.

**Lazy child states.** Expanding a node stores only the priors of its children. A child's
board is computed on its first visit, so unvisited moves cost no board copies.

**CPU by default.** `--device auto` picks CUDA if available and otherwise the CPU. In a
small benchmark on an Apple Silicon machine (16 parallel games), self-play took 3.3 s on
the CPU and 5.2 s on MPS, so MPS is opt-in.

**Bitboard baseline.** The minimax opponent stores positions as integers and detects wins
with shifts, which keeps fixed-depth search practical in pure Python.
