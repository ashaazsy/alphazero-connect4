import json

import numpy as np
import torch

from alphazero_c4.buffer import ReplayBuffer
from alphazero_c4.config import Config
from alphazero_c4.game import Connect4, mirror
from alphazero_c4.minimax import move_scores
from alphazero_c4.network import NetEvaluator, PolicyValueNet, load_model, save_model
from alphazero_c4.players import MCTSPlayer, MinimaxPlayer, RandomPlayer, play_match
from alphazero_c4.selfplay import self_play
from alphazero_c4.train import Trainer


def tiny_cfg(tmp_path, **kw):
    base = dict(
        channels=8, num_blocks=1, simulations=8, games_per_iter=4, selfplay_parallel=4,
        iterations=2, train_steps=5, batch_size=16, min_buffer=10, arena_games=2,
        arena_simulations=4, eval_every=2, eval_games=2, eval_simulations=4,
        eval_minimax_depth=2, device="cpu", out_dir=str(tmp_path),
    )
    base.update(kw)
    return Config(**base)


def test_network_shapes():
    net = PolicyValueNet(16, 2)
    logits, v = net(torch.zeros(5, 3, 6, 7))
    assert logits.shape == (5, 7) and v.shape == (5,)
    assert (v.abs() <= 1).all()


def test_checkpoint_roundtrip(tmp_path):
    net = PolicyValueNet(8, 1).eval()
    save_model(tmp_path / "m.pt", net)
    net2 = load_model(tmp_path / "m.pt", torch.device("cpu"))
    x = torch.randn(2, 3, 6, 7)
    assert torch.allclose(net(x)[0], net2(x)[0], atol=1e-6)


def test_replay_buffer_wraps_and_mirrors():
    buf = ReplayBuffer(10)
    s = np.arange(15, dtype=np.int8).reshape(15, 1, 1) * np.ones((1, 6, 7), dtype=np.int8)
    p = np.tile(np.arange(7, dtype=np.float32) / 21, (15, 1))
    buf.add(s, p, np.zeros(15, dtype=np.float32))
    assert len(buf) == 10
    states, pis, zs = buf.sample(8, np.random.default_rng(0))
    assert states.shape == (8, 6, 7) and pis.shape == (8, 7)
    assert np.allclose(pis.sum(1), 1.0)
    # mirrored or not, the policy must be an (un)reversed ramp
    assert all((r == p[0]).all() or (r == mirror(p[0])).all() for r in pis)


def test_replay_buffer_save_load_preserves_fifo_after_wrap(tmp_path):
    buf = ReplayBuffer(4)
    s = np.arange(6, dtype=np.int8)[:, None, None] * np.ones((1, 6, 7), dtype=np.int8)
    p = np.full((6, 7), 1.0 / 7.0, dtype=np.float32)
    z = np.arange(6, dtype=np.float32)
    buf.add(s, p, z)
    buf.save(tmp_path / "buf.npz")

    buf2 = ReplayBuffer(4)
    buf2.load(tmp_path / "buf.npz")
    assert set(buf2.zs[: len(buf2)].tolist()) == {2.0, 3.0, 4.0, 5.0}
    # Next add should overwrite the oldest element (2.0), keeping 3,4,5,99.
    buf2.add(s[:1], p[:1], np.array([99.0], dtype=np.float32))
    assert set(buf2.zs[: len(buf2)].tolist()) == {3.0, 4.0, 5.0, 99.0}


def test_cli_help_and_play_smoke(tmp_path, monkeypatch, capsys):
    from alphazero_c4.cli import main
    from alphazero_c4.play import play_human

    # Verify CLI subcommands parse help cleanly
    for sub in (["--help"], ["train", "--help"], ["eval", "--help"], ["play", "--help"]):
        try:
            main(sub)
        except SystemExit as exc:
            assert exc.code == 0

    ckpt = tmp_path / "m.pt"
    save_model(ckpt, PolicyValueNet(8, 1))
    inputs = iter(["4", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    play_human(str(ckpt), simulations=4, ai_first=False, device="cpu")
    out = capsys.readouterr().out
    assert "AI plays column" in out


def test_selfplay_targets_are_consistent():
    cfg = tiny_cfg("unused", simulations=6)
    net = PolicyValueNet(8, 1)
    s, pi, z, stats = self_play(NetEvaluator(net, torch.device("cpu")), cfg, 6, np.random.default_rng(0))
    assert len(s) == len(pi) == len(z) == stats.examples
    assert stats.games == 6
    assert set(np.unique(z)).issubset({-1.0, 0.0, 1.0})
    assert np.allclose(pi.sum(1), 1.0, atol=1e-5)
    # policies put zero mass on full columns
    assert (pi[s[:, 0, :] != 0] == 0).all()


def test_minimax_takes_win_and_blocks():
    b = Connect4.initial_board()
    for m in [0, 1, 0, 1, 0]:  # X threatens column 0
        b, _ = Connect4.step(b, m)
    assert int(np.argmax(move_scores(b, 2))) == 0
    b = Connect4.initial_board()
    for m in [0, 1, 2, 1, 4, 1]:  # O threatens column 1; X must block
        b, _ = Connect4.step(b, m)
    assert int(np.argmax(move_scores(b, 2))) == 1


def test_minimax_beats_random():
    rng = np.random.default_rng(0)
    res = play_match(MinimaxPlayer(3, rng), RandomPlayer(rng), 10)
    assert res.wins >= 9 and res.games == 10


def test_play_match_counts_games():
    rng = np.random.default_rng(1)
    res = play_match(RandomPlayer(rng), RandomPlayer(rng), 12)
    assert res.games == 12


def test_mcts_player_vs_random_runs():
    rng = np.random.default_rng(2)
    net = PolicyValueNet(8, 1)
    p = MCTSPlayer(NetEvaluator(net, torch.device("cpu")), 8, rng=rng)
    assert play_match(p, RandomPlayer(rng), 4).games == 4


def test_trainer_end_to_end_and_resume(tmp_path):
    cfg = tiny_cfg(tmp_path)
    Trainer(cfg).run()
    ck = tmp_path / "checkpoints"
    assert (ck / "best.pt").exists() and (ck / "latest.pt").exists() and (ck / "buffer.npz").exists()
    lines = [json.loads(l) for l in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [l["iteration"] for l in lines] == [1, 2]
    assert "train" in lines[0] and "eval" in lines[1]

    cfg2 = tiny_cfg(tmp_path, iterations=3, resume=True)
    t = Trainer(cfg2)
    assert t.iteration == 2 and len(t.buffer) > 0
    t.run()
    assert t.iteration == 3
