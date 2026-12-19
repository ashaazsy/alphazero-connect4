"""Command line interface: ``az-c4 train | eval | play``."""

from __future__ import annotations

import argparse
import dataclasses
from typing import Optional, Sequence

import numpy as np

from .config import Config


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    """Expose every Config field as an optional ``--flag`` (unset flags keep defaults)."""
    for f in dataclasses.fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if f.type is bool:
            parser.add_argument(flag, dest=f.name, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
        else:
            parser.add_argument(flag, dest=f.name, type=f.type, default=argparse.SUPPRESS)


def _make_opponent(spec: str, device, rng: np.random.Generator, cfg_sims: int):
    from .network import NetEvaluator, load_model
    from .players import MCTSPlayer, MinimaxPlayer, RandomPlayer

    if spec == "random":
        return RandomPlayer(rng)
    if spec.startswith("minimax"):
        depth = int(spec.split(":")[1]) if ":" in spec else 4
        return MinimaxPlayer(depth, rng)
    if spec.startswith("checkpoint:"):
        net = load_model(spec.split(":", 1)[1], device)
        return MCTSPlayer(NetEvaluator(net, device), cfg_sims, temperature_moves=2, rng=rng, name=spec)
    raise SystemExit(f"unknown opponent '{spec}' (use random | minimax:N | checkpoint:PATH)")


def cmd_train(args: argparse.Namespace) -> None:
    from .train import Trainer

    overrides = {f.name: getattr(args, f.name) for f in dataclasses.fields(Config) if hasattr(args, f.name)}
    Trainer(Config(**overrides)).run()


def cmd_eval(args: argparse.Namespace) -> None:
    from .network import NetEvaluator, load_model, pick_device
    from .players import MCTSPlayer, play_match

    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)
    net = load_model(args.checkpoint, device)
    player = MCTSPlayer(NetEvaluator(net, device), args.simulations, temperature_moves=2, rng=rng, name="agent")
    for spec in args.opponent:
        opp = _make_opponent(spec, device, rng, args.simulations)
        res = play_match(player, opp, args.games)
        print(f"agent ({args.simulations} sims) vs {spec}: {res}")


def cmd_play(args: argparse.Namespace) -> None:
    from .play import play_human

    play_human(args.checkpoint, args.simulations, args.ai_first, args.device)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="az-c4", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="run the self-play training loop")
    _add_config_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval", help="evaluate a checkpoint against baselines")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--opponent", nargs="+", default=["random", "minimax:4"],
                        help="random | minimax:DEPTH | checkpoint:PATH")
    p_eval.add_argument("--games", type=int, default=40)
    p_eval.add_argument("--simulations", type=int, default=200)
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--seed", type=int, default=0)
    p_eval.set_defaults(func=cmd_eval)

    p_play = sub.add_parser("play", help="play against a checkpoint in the terminal")
    p_play.add_argument("--checkpoint", required=True)
    p_play.add_argument("--simulations", type=int, default=400)
    p_play.add_argument("--ai-first", action="store_true")
    p_play.add_argument("--device", default="auto")
    p_play.set_defaults(func=cmd_play)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
