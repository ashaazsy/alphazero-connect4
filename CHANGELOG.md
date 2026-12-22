# Changelog

## Unreleased

- Added architecture, algorithm, training, results and Python usage guides.
- Replaced the single-seed evaluation results with five seeds and 200 games per opponent.
- Added training metrics, charts and `scripts/plot_metrics.py`.

## 0.1.0 (2026-12-19)

- Connect Four rules with a canonical board.
- Batched MCTS with PUCT selection and root noise.
- Residual policy/value network.
- Self-play training with a replay buffer, gating, evaluation and resume.
- Random and minimax opponents.
- `az-c4` command with `train`, `eval` and `play`.
