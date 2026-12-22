# Soccer Model V2

V2 extends the frozen V1 tournament scripts (`v1.0` through `v1.6.5` in the repository root) in two stages:

1. Reconstructing the complete 104-match 90-minute dataset to audit V1 with a chronological rolling out-of-sample backtest.
2. Replacing Dixon-Coles (whose `rho` kept hitting its upper bound) with a regularized Poisson model to estimate team-strength uncertainty after the group stage (`cutoff_match = 72`).

## Data Reconstruction

All match results follow V1's 90-minute regulation-time rule (ignoring extra time and penalty shootouts). See [`data/sources.md`](data/sources.md) for reconstruction notes.

- [`data/processed/world_cup_2026_90min_results.csv`](data/processed/world_cup_2026_90min_results.csv): Complete 104-match chronological table. Row 1 restores the opening match (`Mexico 2-0 South Africa`) omitted from `v1.6.5`, rows 2–103 preserve the exact 102 frozen V1 matches (`in_frozen_v1 = 1`), and row 104 adds the final (`Spain 0-0 Argentina` after 90 minutes).
- [`data/processed/target_fixtures.csv`](data/processed/target_fixtures.csv): Lists the 16 Round of 32 matchups (matches 73–88) right after the group stage (`cutoff_match = 72`).

## Phase A: V1 Audit and Rolling Baseline

Run from the repository root (`numpy` and `scipy` only):

```bash
python -m v2.experiments.phase_a_data_checks
python -m v2.experiments.phase_a_reproduce_v1
python -m v2.experiments.phase_a_rolling_baseline
```

`phase_a_reproduce_v1.py` recovers the frozen `v1.6.5` Spain vs Argentina forecast (`53.16% / 33.26% / 13.58%`) within `1e-8` from the CSV table. `phase_a_rolling_baseline.py` then refits V1 chronologically before each match starting at match 25 (using the same pre-kickoff cutoff for simultaneous final-round group games) and writes [`rolling_baseline_predictions.csv`](results/tables/rolling_baseline_predictions.csv) and [`rolling_baseline_summary.csv`](results/tables/rolling_baseline_summary.csv):

| Sample | Matches | Mean Brier | Mean Log Loss | Accuracy | `rho` at Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overall | 80 | 0.6189 | 1.0256 | 41.2% | 77.5% |
| Group stage | 48 | 0.6068 | 1.0092 | 47.9% | 62.5% |
| Knockout | 32 | 0.6370 | 1.0501 | 31.2% | 100.0% |

Against a uniform 1X2 baseline (`0.6667` Brier, `1.0986` log loss), rolling V1 comes out ahead overall, mostly on group-stage games. The bigger issue is `rho`: it hits the `0.20` upper bound in 62 of 80 fits, including every knockout match. Rather than carry that correction forward, I went back to independent Poisson rates for the team-strength model in Phase B.

## Phase B: MAP + Laplace Posterior (Match 72)

```bash
python -m v2.experiments.phase_b_fit_uncertainty_model
```

After the 72-match group stage (3 matches per team), `phase_b_fit_uncertainty_model.py` fits a neutral-venue log-linear Poisson model with a global log scoring rate `mu` and zero-sum attack and defense effects for all 48 teams. Team effects use a 48 x 47 orthonormal Helmert basis with a Gaussian prior (`sigma = 0.50`) on team coordinates. The model has 95 parameters in total.

`L-BFGS-B` converges in 24 iterations with a global rate of `1.2158` (90% interval `[1.0739, 1.3765]`) and Hessian condition number `49.0`, saving [`uncertainty_model_state.npz`](results/uncertainty_model_state.npz), [`uncertainty_model_summary.csv`](results/tables/uncertainty_model_summary.csv), and [`team_posterior_summary.csv`](results/tables/team_posterior_summary.csv).

Even with the prior, three group games leave wide error bars: the 90% posterior intervals for attack and defense multipliers still span roughly a three- to fourfold range.

## Status

Taking a break from V2 to focus on my January A-Level exams. I'll pick up from Phase B after exams.
