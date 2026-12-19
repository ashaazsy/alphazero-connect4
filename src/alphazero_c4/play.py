"""Interactive terminal game: human vs. a trained network (with MCTS)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .game import Connect4, render
from .network import NetEvaluator, load_model, pick_device
from .players import MCTSPlayer


def play_human(checkpoint: str, simulations: int = 400, ai_first: bool = False, device: str = "auto") -> None:
    dev = pick_device(device)
    net = load_model(Path(checkpoint), dev)
    ai = MCTSPlayer(NetEvaluator(net, dev), simulations, temperature_moves=0)

    board = Connect4.initial_board()
    sign = 1  # canonical +1 <-> 'X' (first player). Flips every move.
    human_turn = not ai_first
    print("You are X (moves first)." if not ai_first else "You are O (AI moves first).")
    human_sign = 1 if not ai_first else -1

    while True:
        print()
        print(render(board, sign))
        if human_turn:
            legal = Connect4.legal_moves(board)
            while True:
                raw = input("Your move (1-7, q to quit): ").strip().lower()
                if raw in {"q", "quit"}:
                    return
                if raw.isdigit() and 1 <= int(raw) <= 7 and legal[int(raw) - 1]:
                    action = int(raw) - 1
                    break
                print("Invalid move.")
        else:
            root = ai.search([board])[0]
            counts = root.visit_counts()
            action = ai.pick(counts, move_number=10**6)
            dist = " ".join(f"{p:.2f}" for p in counts / counts.sum())
            # root.q is from the AI's (mover's) perspective
            print(f"AI plays column {action + 1}  (win-prob estimate {(root.q + 1) / 2:.0%}; visits {dist})")

        board, value = Connect4.step(board, action)
        sign = -sign
        if value is not None:
            print()
            print(render(board, sign))
            if value == 0.0:
                print("Draw!")
            else:
                mover_sign = -sign  # the player who just moved
                print("You win!" if mover_sign == human_sign else "AI wins!")
            return
        human_turn = not human_turn
