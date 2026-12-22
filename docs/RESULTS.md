# Results

All numbers come from one 40-iteration training run with default hyperparameters and seed 0. The
per-iteration data is in [data/metrics.jsonl](data/metrics.jsonl).

| Training summary | |
|---|---|
| Self-play games | 2,560 |
| Positions generated | 70,531 |
| Compute time | 20 minutes on an Apple Silicon CPU |
| Network size | 375,386 parameters |
| Candidates promoted | 21 of 40 |

## Final strength

The best network played 200 games per opponent (40 for each evaluation seed from 0 to 4), with
200 simulations per move and alternating first moves. A win scores 1 and a draw 0.5.

| Opponent | Wins | Draws | Losses | Score |
|---|---|---|---|---|
| Random player | 200 | 0 | 0 | 1.000 |
| Minimax, depth 4 | 177 | 11 | 12 | 0.913 |
| Minimax, depth 6 | 153 | 16 | 31 | 0.805 |
| Its own iteration-5 checkpoint | 195 | 0 | 5 | 0.975 |

The seeds varied noticeably, which is why the pooled result is reported:

| Seed | Depth 4 (W/D/L) | Depth 6 (W/D/L) | Iteration 5 (W/D/L) |
|---|---|---|---|
| 0 | 40/0/0 | 26/5/9 | 39/0/1 |
| 1 | 33/5/2 | 31/4/5 | 40/0/0 |
| 2 | 33/2/5 | 33/1/6 | 39/0/1 |
| 3 | 36/1/3 | 33/3/4 | 39/0/1 |
| 4 | 35/3/2 | 30/3/7 | 38/0/2 |

The near-perfect score against the iteration-5 checkpoint is the clearest sign of
self-improvement, since both sides used the same search budget.

As an extra check, a 400-simulation search of the empty board gave 386 visits to the centre
column. The centre is the known winning first move under perfect play.

## Progress during training

![Evaluation scores by iteration](images/evaluation.png)

These checks used 20 games and 100 simulations, so they are not directly comparable with the
final table. The minimax score rose from 0.70 at iteration 5 to between 0.75 and 0.875
afterwards. With only 20 games, movements within that range may be noise.

## Losses

![Policy and value loss by iteration](images/losses.png)

Policy loss fell from 1.824 to 1.328. Value loss rose from 0.326 to 0.445. The training data
changes as the agent changes, so losses from different iterations are not measured on the
same positions. A likely reason for the rise is that games between stronger players are
harder to predict, but this was not tested. Match results are the better measure of strength.

## Gating

![Arena scores by iteration](images/arena.png)

Promotions became rarer: 13 of the first 20 candidates were accepted, against 8 of the last
20. At 30 games per match, some decisions will have been down to chance.

## Limitations

- **One training run.** The five seeds vary the evaluation games, not the training, so variation
  between training runs was not measured.
- **Sampling error.** Rough 95% intervals on the score are 0.88 to 0.95 for depth 4 and 0.75 to
  0.86 for depth 6.
- **No perfect opponent.** Connect Four is solved, but the agent was not compared with a
  solver, so its distance from perfect play is unknown.
- **Minimax is a simple baseline.** It has no positional evaluation: it scores positions
  beyond its depth as equal and picks randomly between tied moves.
- **Not exactly reproducible.** The run was interrupted after iteration 3 and resumed, which
  reset the random generator. A new run should show similar behaviour, not identical numbers.

## Reproducing

```bash
uv run az-c4 train --iterations 40 --out-dir runs/main

for seed in 0 1 2 3 4; do
    uv run az-c4 eval --checkpoint runs/main/checkpoints/best.pt \
        --opponent random minimax:4 minimax:6 --games 40 --simulations 200 --seed $seed
done

uv run --with matplotlib python scripts/plot_metrics.py docs/data/metrics.jsonl docs/images
```

The last command regenerates the charts on this page. Add
`checkpoint:runs/main/checkpoints/iter_005.pt` to the opponents if your run saved that file.
