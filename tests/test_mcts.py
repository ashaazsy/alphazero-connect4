import numpy as np
import torch

from alphazero_c4.game import Connect4
from alphazero_c4.mcts import Node, run_mcts, search
from alphazero_c4.network import NetEvaluator, PolicyValueNet


def uniform_evaluator(boards):
    n = len(boards)
    return np.zeros((n, 7), dtype=np.float32), np.zeros(n, dtype=np.float32)


def board_after(moves):
    b = Connect4.initial_board()
    for m in moves:
        b, _ = Connect4.step(b, m)
    return b


def test_finds_immediate_win():
    # X has three stacked in column 0; O has two in column 1. X to move should play 0.
    board = board_after([0, 1, 0, 1, 0])
    root = search(board, uniform_evaluator, 100)
    assert int(np.argmax(root.visit_counts())) == 0


def test_blocks_immediate_loss():
    # O threatens a vertical four in column 1; X (to move) must block at column 1.
    board = board_after([0, 1, 2, 1, 4, 1])
    root = search(board, uniform_evaluator, 300)
    assert int(np.argmax(root.visit_counts())) == 1


def test_visit_counts_sum_and_legality():
    board = board_after([3, 3, 3, 3, 3, 3])  # column 3 is full
    root = search(board, uniform_evaluator, 50)
    counts = root.visit_counts()
    assert counts[3] == 0
    assert counts.sum() == 50  # root expansion counts as visit 1, children get the 50 sims


def test_batched_roots_independent():
    boards = [Connect4.initial_board(), board_after([0, 1, 0, 1, 0])]
    roots = [Node(state=b) for b in boards]
    run_mcts(roots, uniform_evaluator, 40)
    assert all(r.visit_count == 41 for r in roots)
    assert int(np.argmax(roots[1].visit_counts())) == 0


def test_dirichlet_noise_keeps_priors_normalised():
    rng = np.random.default_rng(0)
    root = Node(state=Connect4.initial_board())
    run_mcts([root], uniform_evaluator, 0, dirichlet_alpha=1.0, dirichlet_eps=0.25, rng=rng)
    assert abs(sum(c.prior for c in root.children.values()) - 1.0) < 1e-6


def test_with_real_network():
    net = PolicyValueNet(channels=8, num_blocks=1)
    root = search(Connect4.initial_board(), NetEvaluator(net, torch.device("cpu")), 20)
    assert root.visit_counts().sum() == 20
    assert -1.0 <= root.q <= 1.0
