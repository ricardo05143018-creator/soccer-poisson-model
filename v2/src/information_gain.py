"""
Soccer model v2 information gain tools.
Ranks candidate matches by expected scoreline information gain.
Date: December 2026
"""

import math
import numpy as np


def draw_laplace_samples(state, n_samples, seed):
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(
        state["map_params"],
        state["covariance"],
        size=n_samples,
        method="cholesky"
    )


def posterior_effects(samples, state):
    slices = state["slices"]
    basis = state["basis"]
    return {
        "mu": samples[:, 0],
        "attack": samples[:, slices["attack"]] @ basis.T,
        "defense": samples[:, slices["defense"]] @ basis.T
    }


def score_categories(log_lmbda, max_exact_goals=12):
    goals = np.arange(max_exact_goals + 1)
    log_fact = np.array([math.log(math.factorial(k)) for k in range(max_exact_goals + 1)])
    lmbda = np.exp(log_lmbda)

    # exact Poisson pmf for 0..max_exact_goals plus one tail bin for higher scores
    log_pmf = log_lmbda[:, None] * goals[None, :] - lmbda[:, None] - log_fact[None, :]
    exact = np.exp(log_pmf)
    tail = np.maximum(0.0, 1.0 - np.sum(exact, axis=1))
    categories = np.column_stack([exact, tail])
    return categories / np.sum(categories, axis=1, keepdims=True)


def entropy(probs, axis=None):
    safe = np.where(probs > 0.0, probs, 1.0)
    return -np.sum(probs * np.log(safe), axis=axis)


def scoreline_information(log_lh, log_la, max_exact_goals=12):
    home_probs = score_categories(log_lh, max_exact_goals)
    away_probs = score_categories(log_la, max_exact_goals)
    joint_probs = home_probs[:, :, None] * away_probs[:, None, :]
    conditional_entropy = entropy(home_probs, axis=1) + entropy(away_probs, axis=1)

    predictive = np.mean(joint_probs, axis=0)
    eig = float(entropy(predictive) - np.mean(conditional_entropy))

    # split draws in half to check Monte Carlo rank stability later
    half = len(log_lh) // 2
    eig_h1 = max(0.0, float(entropy(np.mean(joint_probs[:half], axis=0)) - np.mean(conditional_entropy[:half])))
    eig_h2 = max(0.0, float(entropy(np.mean(joint_probs[half:], axis=0)) - np.mean(conditional_entropy[half:])))
    tail_probability = float(np.mean(1.0 - (1.0 - home_probs[:, -1]) * (1.0 - away_probs[:, -1])))

    return {
        "eig_nats": max(0.0, eig),
        "eig_half_1": eig_h1,
        "eig_half_2": eig_h2,
        "predictive_entropy": float(entropy(predictive)),
        "mean_conditional_entropy": float(np.mean(conditional_entropy)),
        "tail_probability": tail_probability
    }


def candidate_information(team_a_idx, team_b_idx, effects, max_exact_goals=12):
    log_lh = effects["mu"] + effects["attack"][:, team_a_idx] - effects["defense"][:, team_b_idx]
    log_la = effects["mu"] + effects["attack"][:, team_b_idx] - effects["defense"][:, team_a_idx]
    result = scoreline_information(log_lh, log_la, max_exact_goals)
    result.update({
        "posterior_mean_total_goals": float(np.mean(np.exp(log_lh) + np.exp(log_la))),
        "sd_log_lambda_a": float(np.std(log_lh, ddof=1)),
        "sd_log_lambda_b": float(np.std(log_la, ddof=1)),
        "corr_log_lambdas": float(np.corrcoef(log_lh, log_la)[0, 1])
    })
    return result