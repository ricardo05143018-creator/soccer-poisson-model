"""
Soccer model v2 EPIG explorer.
Computes 1X2 probabilities and mutual information against target fixtures.
Date: December 2026
"""

import math
import numpy as np


DEFAULT_MAX_GOALS = 14


def match_log_lambdas(team_a_idx, team_b_idx, effects):
    log_lh = effects["mu"] + effects["attack"][:, team_a_idx] - effects["defense"][:, team_b_idx]
    log_la = effects["mu"] + effects["attack"][:, team_b_idx] - effects["defense"][:, team_a_idx]
    return log_lh, log_la


def outcome_probabilities(log_lh, log_la, max_goals=DEFAULT_MAX_GOALS):
    goals = np.arange(max_goals + 1)
    log_fact = np.array([math.log(math.factorial(k)) for k in range(max_goals + 1)])
    lh = np.exp(log_lh)
    la = np.exp(log_la)

    # sum the independent Poisson score grid into Home / Away / Draw probabilities
    ph = np.exp(log_lh[:, None] * goals[None, :] - lh[:, None] - log_fact[None, :])
    pa = np.exp(log_la[:, None] * goals[None, :] - la[:, None] - log_fact[None, :])
    p_draw = np.sum(ph * pa, axis=1)
    p_home = np.sum(ph[:, 1:] * np.cumsum(pa, axis=1)[:, :-1], axis=1)
    p_away = np.sum(pa[:, 1:] * np.cumsum(ph, axis=1)[:, :-1], axis=1)

    probs = np.maximum(np.column_stack([p_home, p_away, p_draw]), 0.0)
    return probs / np.sum(probs, axis=1, keepdims=True)


def target_outcome_probabilities(fixtures, effects, team_to_idx):
    target_probs = []
    for fixture in fixtures:
        home_idx = team_to_idx[fixture["home"]]
        away_idx = team_to_idx[fixture["away"]]
        log_lh, log_la = match_log_lambdas(home_idx, away_idx, effects)
        target_probs.append(outcome_probabilities(log_lh, log_la))
    return np.stack(target_probs, axis=1)


def entropy(probs, axis=None):
    safe = np.where(probs > 0.0, probs, 1.0)
    return -np.sum(probs * np.log(safe), axis=axis)


def outcome_information(probs):
    predictive = np.mean(probs, axis=0)
    conditional = entropy(probs, axis=1)
    return float(entropy(predictive) - np.mean(conditional))


def mutual_information_by_target(candidate_probs, target_probs):
    n_samples = len(candidate_probs)
    n_targets = target_probs.shape[1]
    cand_marginal = np.mean(candidate_probs, axis=0)
    mi = np.zeros(n_targets)

    # 3x3 (candidate 1X2 x target 1X2) joint outcome table for each target fixture
    for t in range(n_targets):
        targ_probs = target_probs[:, t, :]
        targ_marginal = np.mean(targ_probs, axis=0)
        joint = (candidate_probs.T @ targ_probs) / n_samples
        indep = np.outer(cand_marginal, targ_marginal)
        mask = (joint > 0.0) & (indep > 0.0)
        mi[t] = np.sum(joint[mask] * np.log(joint[mask] / indep[mask]))

    return mi


def candidate_target_information(candidate_probs, target_probs, target_weights):
    target_mi = mutual_information_by_target(candidate_probs, target_probs)
    epig = float(np.dot(target_weights, target_mi))
    outcome_eig = outcome_information(candidate_probs)

    half = len(candidate_probs) // 2
    epig_h1 = float(np.dot(target_weights, mutual_information_by_target(candidate_probs[:half], target_probs[:half])))
    epig_h2 = float(np.dot(target_weights, mutual_information_by_target(candidate_probs[half:], target_probs[half:])))

    return {
        "epig_nats": max(0.0, epig),
        "outcome_eig_nats": max(0.0, outcome_eig),
        "target_mi_nats": np.maximum(target_mi, 0.0),
        "epig_half_1": max(0.0, epig_h1),
        "epig_half_2": max(0.0, epig_h2),
        "candidate_predictive": np.mean(candidate_probs, axis=0)
    }


def conditional_target_predictions(candidate_probs, target_probs):
    n_samples = len(candidate_probs)
    n_targets = target_probs.shape[1]
    cand_marginal = np.mean(candidate_probs, axis=0)
    updated = np.zeros((n_targets, 3, 3))

    for t in range(n_targets):
        joint = (candidate_probs.T @ target_probs[:, t, :]) / n_samples
        updated[t] = joint / cand_marginal[:, None]

    return updated