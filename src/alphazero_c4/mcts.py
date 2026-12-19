"""Monte-Carlo tree search with PUCT selection (AlphaZero).

Conventions
-----------
* Every node stores a canonical board (player to move = +1).
* ``value_sum / visit_count`` is the mean value *from the point of view of the
  player to move at that node*. When a parent evaluates a child it therefore uses
  ``-child.Q``.
* Selection maximises ``Q(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))``.

:func:`run_mcts` advances many independent search trees in lock-step so that the
neural-network evaluations of all trees' leaves are batched into one forward pass.
"""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .game import NUM_ACTIONS, Connect4

Evaluator = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


class Node:
    __slots__ = (
        "parent",
        "action",
        "prior",
        "visit_count",
        "value_sum",
        "children",
        "state",
        "terminal_value",
        "expanded",
    )

    def __init__(
        self,
        state: Optional[np.ndarray] = None,
        parent: Optional["Node"] = None,
        action: int = -1,
        prior: float = 0.0,
        terminal_value: Optional[float] = None,
    ):
        self.parent = parent
        self.action = action
        self.prior = prior
        self.visit_count = 0
        self.value_sum = 0.0
        self.children: dict[int, Node] = {}
        self.state = state  # materialised lazily for children
        self.terminal_value = terminal_value
        self.expanded = False

    @property
    def q(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count else 0.0

    def visit_counts(self) -> np.ndarray:
        counts = np.zeros(NUM_ACTIONS, dtype=np.float64)
        for a, child in self.children.items():
            counts[a] = child.visit_count
        return counts


def _expand(node: Node, logits: np.ndarray) -> None:
    legal = Connect4.legal_moves(node.state)
    masked = np.where(legal, logits.astype(np.float64), -np.inf)
    masked -= masked.max()
    probs = np.exp(masked)
    probs /= probs.sum()
    for a in np.nonzero(legal)[0]:
        node.children[int(a)] = Node(parent=node, action=int(a), prior=float(probs[a]))
    node.expanded = True


def _select_child(node: Node, c_puct: float) -> Node:
    sqrt_n = math.sqrt(max(node.visit_count, 1))
    best_score = -math.inf
    best_child = None
    for child in node.children.values():
        n = child.visit_count
        q = -child.value_sum / n if n else 0.0
        score = q + c_puct * child.prior * sqrt_n / (1 + n)
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def _select_leaf(root: Node, c_puct: float) -> Node:
    node = root
    while node.expanded:
        node = _select_child(node, c_puct)
        if node.state is None:  # first visit: build the position
            node.state, node.terminal_value = Connect4.step(node.parent.state, node.action)
    return node


def _backup(leaf: Node, value: float) -> None:
    """``value`` is from the perspective of the player to move at ``leaf``."""
    node: Optional[Node] = leaf
    while node is not None:
        node.visit_count += 1
        node.value_sum += value
        value = -value
        node = node.parent


def _add_dirichlet_noise(root: Node, alpha: float, eps: float, rng: np.random.Generator) -> None:
    children = list(root.children.values())
    noise = rng.dirichlet([alpha] * len(children))
    for child, n in zip(children, noise):
        child.prior = (1 - eps) * child.prior + eps * float(n)


def run_mcts(
    roots: Sequence[Node],
    evaluator: Evaluator,
    num_simulations: int,
    c_puct: float = 1.5,
    dirichlet_alpha: Optional[float] = None,
    dirichlet_eps: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> None:
    """Run ``num_simulations`` simulations on every (fresh, non-terminal) root.

    Root Dirichlet noise is applied once, right after the root is expanded, when
    ``dirichlet_alpha`` is given (self-play exploration).
    """
    if not roots:
        return
    rng = rng or np.random.default_rng()

    # Expand all roots with one batched evaluation.
    fresh = [r for r in roots if not r.expanded]
    if fresh:
        logits, values = evaluator(np.stack([r.state for r in fresh]))
        for r, lg, v in zip(fresh, logits, values):
            _expand(r, lg)
            _backup(r, float(v))
            if dirichlet_alpha is not None:
                _add_dirichlet_noise(r, dirichlet_alpha, dirichlet_eps, rng)

    for _ in range(num_simulations):
        pending: List[Node] = []
        for root in roots:
            leaf = _select_leaf(root, c_puct)
            if leaf.terminal_value is not None:
                _backup(leaf, leaf.terminal_value)
            else:
                pending.append(leaf)
        if pending:
            logits, values = evaluator(np.stack([n.state for n in pending]))
            for leaf, lg, v in zip(pending, logits, values):
                _expand(leaf, lg)
                _backup(leaf, float(v))


def search(
    board: np.ndarray,
    evaluator: Evaluator,
    num_simulations: int,
    c_puct: float = 1.5,
    dirichlet_alpha: Optional[float] = None,
    dirichlet_eps: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> Node:
    """Convenience wrapper: search a single position and return the root."""
    root = Node(state=board)
    run_mcts([root], evaluator, num_simulations, c_puct, dirichlet_alpha, dirichlet_eps, rng)
    return root
