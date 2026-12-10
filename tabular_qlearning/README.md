# Tabular Q-learning

Off-policy temporal-difference learning with a Q-table. The four continuous observations of CartPole-v1 are split into intervals, then converted into a row number of the table.

Back to the [main README](../README.md) for the common methodology.

## Usage

The training loop is in `qlearning.py`, the discretization in `discretization.py`, and the evaluation, policy and plotting in the `common/` folder. The calls to run are in `run.py`: training is commented out by default, and only evaluation is active. Uncomment the configuration you want, then run from the repository root:

```bash
python -m tabular_qlearning.run
```

Each training run saves the table in `train/` and records the reward curve.

## Results

### Selected benchmark: 10 intervals, 10,000 episodes, 25 seeds

- **Configuration**: 10 intervals per variable, γ = 0.98. ε decreases from 1 to 0.05 by 9.5e-5 per episode, reaching its floor at the last episode. α decreases from 0.05 to 0.005 by 4.5e-6 per episode, reaching its floor at the last episode. Training seeds 1 to 25.
- **Evaluation**: greedy policy (ε = 0), 100 episodes, fixed evaluation seed 1000, identical for all seeds.

Summary over the 25 seeds:

- Mean of the means: 407.8; median: 497.2; standard deviation across seeds: 132.5.
- 95% confidence interval of the mean: about 356 to 460.
- Seeds that converge (success rate ≥ 0.8): 15 out of 25 (seeds 1 to 6, 8 to 11, 14, 15, 17, 20 and 24). The 95% interval for this proportion is roughly 40% to 80%.
- Partial seeds (success rate between 0.15 and 0.46): 4 out of 25 (seeds 7, 12, 16 and 25).
- Seeds with no successful episode: 6 out of 25 (seeds 13, 18, 19, 21, 22 and 23).

| Seed | Mean | Std. dev. | Success rate |
|---|---|---|---|
| 1 | 496.77 | 13.32 | 0.93 |
| 2 | 500.00 | 0.00 | 1.00 |
| 3 | 497.19 | 19.14 | 0.96 |
| 4 | 499.73 | 2.69 | 0.99 |
| 5 | 500.00 | 0.00 | 1.00 |
| 6 | 497.54 | 17.86 | 0.97 |
| 7 | 343.16 | 157.44 | 0.43 |
| 8 | 498.90 | 10.94 | 0.99 |
| 9 | 499.94 | 0.60 | 0.99 |
| 10 | 499.74 | 2.59 | 0.99 |
| 11 | 499.97 | 0.30 | 0.99 |
| 12 | 433.91 | 75.28 | 0.46 |
| 13 | 145.63 | 27.47 | 0.00 |
| 14 | 498.91 | 8.78 | 0.97 |
| 15 | 499.66 | 3.38 | 0.99 |
| 16 | 368.05 | 83.69 | 0.15 |
| 17 | 497.12 | 19.38 | 0.96 |
| 18 | 203.80 | 30.89 | 0.00 |
| 19 | 180.94 | 28.54 | 0.00 |
| 20 | 500.00 | 0.00 | 1.00 |
| 21 | 156.96 | 24.62 | 0.00 |
| 22 | 181.56 | 30.74 | 0.00 |
| 23 | 286.73 | 51.18 | 0.00 |
| 24 | 498.62 | 10.34 | 0.98 |
| 25 | 410.23 | 94.65 | 0.34 |

### Other tests (for comparison)

- **10 intervals, 3,000 episodes, 30 seeds** : mean about 186, median about 188, no converging seed. The files of this run were replaced by the 10,000-episode benchmark; only the values are kept here.
- **10 intervals, 10,000 episodes, 25 seeds, first schedule**: mean 249.7, median 216.8, 3 converging seeds. This run used the 3,000-episode decrement (ε reached its floor around episode 3,000), so it is superseded by the benchmark above.
- **8 intervals, 10,000 episodes, 25 seeds**: mean about 181, median about 182, no converging seed. Run with the same mismatched decrement, so not comparable with the benchmark above.
- **8 intervals, 3,000 episodes, 2 seeds**: 169 and 163, no converging seed. Too few seeds to conclude.
- **8 intervals, γ = 0.98, α = 0.02**: 497 on a single evaluation. Different schedule, to be considered exploratory.
- **6 intervals, γ = 0.95, α = 0.05**: 124 on a single evaluation. Exploratory.
- **10 intervals, 10,000 episodes, first 6 seeds (earlier run)**: results not retained. The values were identical to those of a 1,000-episode run, which points to old `.npy` files being loaded at evaluation.

### Provisional conclusion

With the corrected exploration schedule, tabular Q-learning reaches the 500 ceiling on 15 of 25 seeds, but not on all of them: 6 seeds stay below 300. The exploration schedule, the number of episodes, the number of intervals and the bounds all influence the result.

## Limits

- CartPole-v1 is a simple environment with continuous observations; the conclusions do not automatically extend to other environments.
- Tabular Q-learning requires discretizing the observations. The choice of bounds and of the number of intervals strongly influences the result.
