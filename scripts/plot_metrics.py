"""Plot a training run's metrics.jsonl.

Usage:
    uv run --with matplotlib python scripts/plot_metrics.py docs/data/metrics.jsonl docs/images
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(metrics: str, out_dir: str) -> None:
    rows = [json.loads(line) for line in Path(metrics).read_text().splitlines() if line.strip()]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})

    trained = [r for r in rows if "train" in r]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, color in zip(axes, ("policy_loss", "value_loss"), ("tab:blue", "tab:orange")):
        ax.plot([r["iteration"] for r in trained], [r["train"][key] for r in trained], color=color)
        ax.set(title=key.replace("_", " ").capitalize(), xlabel="Iteration")
    fig.tight_layout()
    fig.savefig(out / "losses.png", dpi=150)

    evals = [r for r in rows if "eval" in r]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for name in evals[0]["eval"] if evals else []:
        scores = []
        for r in evals:
            e = r["eval"][name]
            scores.append((e["wins"] + 0.5 * e["draws"]) / (e["wins"] + e["draws"] + e["losses"]))
        ax.plot([r["iteration"] for r in evals], scores, marker="o", label=f"vs {name}")
    ax.set(title="Score of the best network against fixed opponents", xlabel="Iteration", ylabel="Score", ylim=(0, 1.05))
    if evals:
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "evaluation.png", dpi=150)

    arena = [r for r in rows if "arena_score" in r]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for accepted, color, label in ((True, "tab:green", "accepted"), (False, "tab:gray", "rejected")):
        sel = [r for r in arena if r["accepted"] is accepted]
        ax.bar([r["iteration"] for r in sel], [r["arena_score"] for r in sel], color=color, label=label)
    ax.axhline(0.55, color="black", linestyle="--", linewidth=1, label="threshold (0.55)")
    ax.set(title="Arena: candidate vs current best", xlabel="Iteration", ylabel="Candidate score", ylim=(0, 1.1))
    ax.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(out / "arena.png", dpi=150)

    sp = [r["selfplay"] for r in rows]
    print("iterations", len(rows), "| games", sum(s["games"] for s in sp), "| positions", sum(s["examples"] for s in sp))
    print("first/second/draw", *(sum(s[k] for s in sp) for k in ("first_wins", "second_wins", "draws")))
    print("accepted", sum(r["accepted"] for r in arena), "of", len(arena))
    print("minutes", round(sum(r["seconds"] for r in rows) / 60, 1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
