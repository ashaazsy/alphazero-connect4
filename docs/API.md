# Using it from Python

The examples need a trained checkpoint. See [TRAINING.md](TRAINING.md) to create one.

## Choose a move

```python
from alphazero_c4.game import Connect4, render
from alphazero_c4.mcts import search
from alphazero_c4.network import NetEvaluator, load_model, pick_device

device = pick_device("auto")
net = load_model("runs/main/checkpoints/best.pt", device)

board = Connect4.initial_board()
board, outcome = Connect4.step(board, 3)  # columns are 0 to 6

root = search(board, NetEvaluator(net, device), num_simulations=200)
print(render(board, sign=-1))             # O is to move, so swap the symbols
print("best column:", root.visit_counts().argmax())
print("expected result for the player to move:", root.q)
```

`root.q` ranges from -1 (loss) to +1 (win).

`Connect4.step` returns `(next_board, outcome)`. The outcome is `None` while the game
continues, `0.0` for a draw, and `-1.0` if the move just played won. It is negative because
it is from the viewpoint of the *next* player.

## Run a match

```python
import numpy as np

from alphazero_c4.players import MCTSPlayer, MinimaxPlayer, play_match

rng = np.random.default_rng(0)
agent = MCTSPlayer(NetEvaluator(net, device), simulations=200, temperature_moves=2, rng=rng)
print(play_match(agent, MinimaxPlayer(depth=4, rng=rng), num_games=20))
```

Results are from the first player's viewpoint, and the two sides alternate who starts. A
few sampled opening moves (`temperature_moves=2`) stop the games from being near-copies.

## Add an opponent

A player is any object with this method:

```python
class LeftmostPlayer:
    name = "leftmost"

    def act(self, boards, move_numbers):
        """Return one legal column for each board. The player to move is +1."""
        return [int(Connect4.legal_moves(b).argmax()) for b in boards]
```

## Use a different evaluator

The search accepts any function from a batch of boards `(B, 6, 7)` to policy logits `(B, 7)`
and values `(B,)`. This one runs MCTS with no neural network:

```python
def uniform(boards):
    return np.zeros((len(boards), 7)), np.zeros(len(boards))

root = search(Connect4.initial_board(), uniform, num_simulations=500)
```

## Train from code

```python
from alphazero_c4.config import Config
from alphazero_c4.train import Trainer

Trainer(Config(iterations=10, out_dir="runs/from_python")).run()
```
