# Algorithm

The method combines a search that improves on the network's suggestions with a network that
learns to imitate the search. Default values below come from `config.py`.

## 1. Search: MCTS with PUCT

The network gives each position $s$ a prior $P(s,a)$ over moves and a value
$v \in [-1, 1]$ for the player to move. Every simulation has three steps.

**Select.** From the root, repeatedly take the move that maximises

$$
Q(s,a) + c_{\text{puct}} \, P(s,a) \, \frac{\sqrt{N(s)}}{1 + N(s,a)}
$$

$Q$ is the average result found so far and favours moves that have worked. The second term
favours moves the network likes that have few visits, and shrinks as visits grow. The
default $c_{\text{puct}}$ is 1.5, and an unvisited move has $Q = 0$.

**Expand and evaluate.** At a new position, the network supplies priors and a value. Full
columns are masked out before the softmax. If the game is over, the exact result is used
instead of the network.

**Back up.** The value is added to every node on the path, changing sign at each step
because the players alternate. Nodes store values for *their own* player to move, so a
parent reads a child's value as $-Q_{\text{child}}$.

There are no random rollouts: the value head replaces them.

## 2. Self-play: creating training data

For each move, the search runs 100 simulations. The visit counts give the policy target:

$$
\pi(a \mid s) = \frac{N(s,a)}{\sum_b N(s,b)}
$$

Two mechanisms keep games varied:

- **Root noise:** $P(s,a) \leftarrow 0.75\,P(s,a) + 0.25\,\eta_a$, with
  $\eta \sim \text{Dirichlet}(1.0)$.
- **Temperature:** the first 10 plies are sampled from $\pi$. Later moves use the most
  visited column.

When a game ends, each position is labelled with the outcome $z$ from the viewpoint of its
player to move: $+1$ for a win, $0$ for a draw, $-1$ for a loss.

## 3. Learning

The network minimises

$$
L = -\sum_a \pi(a \mid s) \log p(a \mid s) + (z - v)^2
$$

It uses AdamW (learning rate 0.001, weight decay 0.0001) with gradient clipping at norm 5.
Each iteration takes 200 steps on batches of 128. Since Connect Four is symmetric, each
sample is mirrored left-to-right with probability 0.5, along with its policy.

## 4. Gating

The candidate plays 30 games against the current best, with 50 simulations per move. It is
promoted if it scores at least 0.55, where a draw counts as half a win. Otherwise, its
weights are rolled back to the best network's.

## Differences from the published AlphaZero

| Aspect | AlphaZero | This project |
|---|---|---|
| Choosing the self-play network | Always the latest | Gated, as in AlphaGo Zero. `--no-gating` uses the latest |
| Optimiser | SGD with momentum | AdamW |
| Exploration constant | Grows slowly with visits | Fixed at 1.5 |
| Search tree | Reused between moves | Rebuilt for every move |
| Symmetry | Not used, to stay general across games | Left-right mirroring |
| Input | Board history and game-specific planes | Current position only, which is sufficient for Connect Four |
| Scale | Thousands of TPUs for self-play | One laptop CPU |

## References

- Silver et al., [Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm](https://arxiv.org/abs/1712.01815), 2017 (AlphaZero).
- Silver et al., [Mastering the game of Go without human knowledge](https://www.nature.com/articles/nature24270), *Nature*, 2017 (AlphaGo Zero).
