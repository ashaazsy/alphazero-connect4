"""The self-improving loop: self-play -> train -> gate -> evaluate -> checkpoint."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .buffer import ReplayBuffer
from .config import Config
from .game import encode
from .network import NetEvaluator, PolicyValueNet, load_model, pick_device, save_model
from .players import MCTSPlayer, MinimaxPlayer, RandomPlayer, play_match
from .selfplay import self_play


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.out = Path(cfg.out_dir)
        (self.out / "checkpoints").mkdir(parents=True, exist_ok=True)
        cfg.save(self.out / "config.json")

        torch.manual_seed(cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.device = pick_device(cfg.device)

        # `net` is the network being trained; `best` generates self-play data.
        self.net = PolicyValueNet(cfg.channels, cfg.num_blocks).to(self.device)
        self.best = copy.deepcopy(self.net)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.buffer = ReplayBuffer(cfg.buffer_size)
        self.iteration = 0

        latest = self.out / "checkpoints" / "latest.pt"
        if cfg.resume and latest.exists():
            self._load(latest)
        else:
            save_model(self.out / "checkpoints" / "best.pt", self.best)

    # ------------------------------------------------------------------ io
    def _save(self) -> None:
        ck = self.out / "checkpoints"
        torch.save(
            {
                "iteration": self.iteration,
                "net": self.net.state_dict(),
                "best": self.best.state_dict(),
                "opt": self.opt.state_dict(),
            },
            ck / "latest.pt",
        )
        self.buffer.save(ck / "buffer.npz")

    def _load(self, path: Path) -> None:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.best.load_state_dict(ck["best"])
        self.opt.load_state_dict(ck["opt"])
        self.iteration = ck["iteration"]
        buf = path.parent / "buffer.npz"
        if buf.exists():
            self.buffer.load(buf)
        log(f"resumed from iteration {self.iteration} ({len(self.buffer)} buffered positions)")

    # ------------------------------------------------------------ training
    def _train(self) -> Dict[str, float]:
        cfg = self.cfg
        self.net.train()
        tot_p = tot_v = 0.0
        for _ in range(cfg.train_steps):
            states, pis, zs = self.buffer.sample(cfg.batch_size, self.rng)
            x = torch.from_numpy(encode(states)).to(self.device)
            pi = torch.from_numpy(pis).to(self.device)
            z = torch.from_numpy(zs).to(self.device)

            logits, v = self.net(x)
            policy_loss = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            value_loss = F.mse_loss(v, z)
            loss = policy_loss + value_loss

            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.opt.step()
            tot_p += policy_loss.item()
            tot_v += value_loss.item()
        return {"policy_loss": tot_p / cfg.train_steps, "value_loss": tot_v / cfg.train_steps}

    def _arena(self) -> float:
        cfg = self.cfg
        mk = lambda net, name: MCTSPlayer(  # noqa: E731
            NetEvaluator(net, self.device),
            cfg.arena_simulations,
            cfg.c_puct,
            cfg.arena_temp_moves,
            self.rng,
            name,
        )
        res = play_match(mk(self.net, "candidate"), mk(self.best, "best"), cfg.arena_games)
        log(f"  arena candidate vs best: {res}")
        return res.score

    def evaluate(self, net: Optional[PolicyValueNet] = None) -> Dict[str, dict]:
        """Strength of ``net`` (default: best) vs. random and depth-limited minimax."""
        cfg = self.cfg
        player = MCTSPlayer(
            NetEvaluator(net or self.best, self.device),
            cfg.eval_simulations,
            cfg.c_puct,
            temperature_moves=2,
            rng=self.rng,
        )
        out = {}
        for opp in (RandomPlayer(self.rng), MinimaxPlayer(cfg.eval_minimax_depth, self.rng)):
            res = play_match(player, opp, cfg.eval_games)
            out[opp.name] = {"wins": res.wins, "draws": res.draws, "losses": res.losses}
            log(f"  eval vs {opp.name}: {res}")
        return out

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        cfg = self.cfg
        log(f"device={self.device}  out_dir={self.out}  iterations={cfg.iterations}")
        metrics_path = self.out / "metrics.jsonl"

        while self.iteration < cfg.iterations:
            self.iteration += 1
            it = self.iteration
            t0 = time.time()
            record: dict = {"iteration": it}

            # 1) self-play with the current best network
            data_net = self.best if cfg.gating else self.net
            states, pis, zs, sp = self_play(NetEvaluator(data_net, self.device), cfg, cfg.games_per_iter, self.rng)
            self.buffer.add(states, pis, zs)
            record["selfplay"] = {
                "games": sp.games,
                "examples": sp.examples,
                "avg_length": sp.avg_length,
                "first_wins": sp.first_player_wins,
                "second_wins": sp.second_player_wins,
                "draws": sp.draws,
                "seconds": sp.seconds,
            }
            log(
                f"iter {it}/{cfg.iterations}: self-play {sp.games} games, {sp.examples} positions "
                f"(avg len {sp.avg_length:.1f}; P1/P2/draw {sp.first_player_wins}/"
                f"{sp.second_player_wins}/{sp.draws}) in {sp.seconds:.1f}s; buffer={len(self.buffer)}"
            )

            # 2) train on the replay buffer
            if len(self.buffer) >= cfg.min_buffer:
                record["train"] = self._train()
                log(f"  train: policy {record['train']['policy_loss']:.3f}  value {record['train']['value_loss']:.3f}")

                # 3) gate: only promote the candidate if it beats the current best
                accepted = True
                if cfg.gating:
                    score = self._arena()
                    accepted = score >= cfg.win_threshold
                    record["arena_score"] = score
                record["accepted"] = accepted
                if accepted:
                    self.best.load_state_dict(self.net.state_dict())
                    save_model(self.out / "checkpoints" / "best.pt", self.best, iteration=it)
                    if cfg.snapshot_every and it % cfg.snapshot_every == 0:
                        save_model(self.out / "checkpoints" / f"iter_{it:03d}.pt", self.best, iteration=it)
                elif cfg.gating:
                    self.net.load_state_dict(self.best.state_dict())  # roll back
                log(f"  candidate {'ACCEPTED' if accepted else 'rejected'}")

            # 4) periodic evaluation against fixed baselines
            if cfg.eval_every and it % cfg.eval_every == 0:
                record["eval"] = self.evaluate()

            record["seconds"] = time.time() - t0
            with open(metrics_path, "a") as f:
                f.write(json.dumps(record) + "\n")
            self._save()
        log("training finished; best network at " + str(self.out / "checkpoints" / "best.pt"))
