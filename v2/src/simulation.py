"""
Soccer model v2 posterior-world simulation.
Checks whether EPIG becomes an actual target log-score improvement.
Date: December 2026
"""

import math
import numpy as np

from v2.src.explorer import conditional_target_predictions


def sample_categories(probs, rng):
    draws = rng.random(len(probs))
    cumulative = np.cumsum(probs, axis=1)
    return np.sum(draws[:, None] > cumulative, axis=1)


def simulate_log_score_gain(candidate_probs, target_probs, target_weights,
                            n_simulations, seed):
    rng = np.random.default_rng(seed)
    n_posterior_samples = len(candidate_probs)
    n_targets = target_probs.shape[1]

    # pick a posterior draw as the true world, then simulate candidate and target outcomes
    true_draws = rng.integers(0, n_posterior_samples, size=n_simulations)
    target_idx = rng.choice(n_targets, size=n_simulations, p=target_weights)

    candidate_outcome = sample_categories(candidate_probs[true_draws], rng)
    target_outcome = sample_categories(target_probs[true_draws, target_idx], rng)

    baseline = np.mean(target_probs, axis=0)
    updated = conditional_target_predictions(candidate_probs, target_probs)
    baseline_score = np.log(baseline[target_idx, target_outcome])
    updated_score = np.log(updated[target_idx, candidate_outcome, target_outcome])
    gains = updated_score - baseline_score
    mc_se = np.std(gains, ddof=1) / math.sqrt(n_simulations)

    return {
        "mean_log_score_gain_nats": float(np.mean(gains)),
        "mc_se_nats": float(mc_se),
        "gain_q05_nats": float(np.quantile(gains, 0.05)),
        "gain_q50_nats": float(np.quantile(gains, 0.50)),
        "gain_q95_nats": float(np.quantile(gains, 0.95)),
        "positive_gain_rate": float(np.mean(gains > 0.0))
    }
