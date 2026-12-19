import numpy as np
import pytest

from alphazero_c4.game import Connect4, encode, mirror


def play(moves):
    """Play a column sequence from the start; returns (canonical board, last value)."""
    board, value = Connect4.initial_board(), None
    for m in moves:
        board, value = Connect4.step(board, m)
    return board, value


def test_initial_board_all_legal():
    b = Connect4.initial_board()
    assert b.shape == (6, 7)
    assert Connect4.legal_moves(b).all()


def test_gravity_and_canonical_flip():
    b, v = play([3])
    assert v is None
    # After one move the board is negated: the disc belongs to the opponent (-1), bottom row.
    assert b[5, 3] == -1 and np.count_nonzero(b) == 1


def test_vertical_win():
    # X plays col 0 four times, O plays col 1 in between
    _, v = play([0, 1, 0, 1, 0, 1, 0])
    assert v == -1.0  # mover (X) won => next player's value is -1


def test_horizontal_win():
    _, v = play([0, 0, 1, 1, 2, 2, 3])
    assert v == -1.0


def test_diagonal_wins():
    # Rising diagonal for X: (5,0),(4,1),(3,2),(2,3)
    _, v = play([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3])
    assert v == -1.0
    # Falling diagonal for X mirrored
    _, v = play([6, 5, 5, 4, 4, 3, 4, 3, 3, 0, 3])
    assert v == -1.0


def test_no_false_win_on_three():
    _, v = play([0, 1, 0, 1, 0])
    assert v is None


def test_full_column_is_illegal():
    b = Connect4.initial_board()
    for _ in range(3):
        b, _ = Connect4.step(b, 0)
        b, _ = Connect4.step(b, 0)
    assert not Connect4.legal_moves(b)[0]
    with pytest.raises(ValueError):
        Connect4.step(b, 0)


def test_draw_when_board_fills_without_four():
    # Random playouts: find a game that ends in a draw and check it's a full board.
    rng = np.random.default_rng(0)
    for _ in range(20000):
        board, value = Connect4.initial_board(), None
        while value is None:
            a = int(rng.choice(np.flatnonzero(Connect4.legal_moves(board))))
            board, value = Connect4.step(board, a)
        if value == 0.0:
            assert (board != 0).all()
            return
    raise AssertionError("no drawn game found in random playouts")


def test_encode_shape_and_planes():
    b, _ = play([3, 3])
    x = encode(b)
    assert x.shape == (1, 3, 6, 7) and x.dtype == np.float32
    assert x[0, 0].sum() == 1 and x[0, 1].sum() == 1  # one disc each
    assert x[0, 2].sum() == 7  # seven playable cells (one per column)
    assert x[0, 2, 3, 3] == 1  # column 3 now has two discs, next lands on row 3


def test_mirror_roundtrip():
    b, _ = play([0, 1, 2])
    assert (mirror(mirror(b)) == b).all()
