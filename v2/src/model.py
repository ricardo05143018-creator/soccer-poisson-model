"""
Soccer model v2 uncertainty model.
Fits a neutral-venue Poisson model with a Gaussian prior and Laplace covariance.
Date: December 2026
"""

import math
import os
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize


MU_PRIOR_MEAN = math.log(1.30)
MU_PRIOR_SD = 0.75
TEAM_PRIOR_SD = 0.50
HESSIAN_STEP = 1e-4
Z_90 = 1.6448536269514722


def parameter_slices(n_teams):
    n_free = n_teams - 1
    return {
        "attack": slice(1, 1 + n_free),
        "defense": slice(1 + n_free, 1 + 2 * n_free),
        "n_params": 1 + 2 * n_free
    }


def build_model_data(matches):
    team_names = sorted(list(set(
        [m["home"] for m in matches] + [m["away"] for m in matches]
    )))
    team_to_idx = {name: i for i, name in enumerate(team_names)}
    # helmert basis gives sum-to-zero team effects without dropping a reference team
    basis = helmert(len(team_names), full=False).T
    h_goals = np.array([m["h_goals"] for m in matches], dtype=float)
    a_goals = np.array([m["a_goals"] for m in matches], dtype=float)
    log_fact_const = sum(math.lgamma(g + 1.0) for g in h_goals) + sum(math.lgamma(g + 1.0) for g in a_goals)

    return {
        "team_names": team_names,
        "team_to_idx": team_to_idx,
        "home_idx": np.array([team_to_idx[m["home"]] for m in matches]),
        "away_idx": np.array([team_to_idx[m["away"]] for m in matches]),
        "h_goals": h_goals,
        "a_goals": a_goals,
        "log_fact_const": log_fact_const,
        "basis": basis,
        "slices": parameter_slices(len(team_names))
    }


def unpack_params(params, data):
    slices = data["slices"]
    attack_coords = params[slices["attack"]]
    defense_coords = params[slices["defense"]]

    return {
        "mu": params[0],
        "attack_coords": attack_coords,
        "defense_coords": defense_coords,
        "attack": data["basis"] @ attack_coords,
        "defense": data["basis"] @ defense_coords
    }


def negative_log_posterior(params, data, team_prior_sd=TEAM_PRIOR_SD):
    values = unpack_params(params, data)
    home_idx = data["home_idx"]
    away_idx = data["away_idx"]

    eta_h = values["mu"] + values["attack"][home_idx] - values["defense"][away_idx]
    eta_a = values["mu"] + values["attack"][away_idx] - values["defense"][home_idx]

    nlp = np.sum(np.exp(eta_h) - data["h_goals"] * eta_h)
    nlp += np.sum(np.exp(eta_a) - data["a_goals"] * eta_a)
    nlp += data["log_fact_const"]

    # L2 prior on team coordinates keeps small-sample estimates from blowing up
    nlp += 0.5 * ((values["mu"] - MU_PRIOR_MEAN) / MU_PRIOR_SD) ** 2
    nlp += 0.5 * np.sum(values["attack_coords"] ** 2) / (team_prior_sd ** 2)
    nlp += 0.5 * np.sum(values["defense_coords"] ** 2) / (team_prior_sd ** 2)
    return float(nlp)


def posterior_gradient(params, data, team_prior_sd=TEAM_PRIOR_SD):
    values = unpack_params(params, data)
    slices = data["slices"]
    home_idx = data["home_idx"]
    away_idx = data["away_idx"]

    eta_h = values["mu"] + values["attack"][home_idx] - values["defense"][away_idx]
    eta_a = values["mu"] + values["attack"][away_idx] - values["defense"][home_idx]
    residual_h = np.exp(eta_h) - data["h_goals"]
    residual_a = np.exp(eta_a) - data["a_goals"]

    attack_grad = np.zeros(len(data["team_names"]))
    defense_grad = np.zeros(len(data["team_names"]))
    np.add.at(attack_grad, home_idx, residual_h)
    np.add.at(attack_grad, away_idx, residual_a)
    np.add.at(defense_grad, away_idx, -residual_h)
    np.add.at(defense_grad, home_idx, -residual_a)

    grad = np.zeros(slices["n_params"])
    grad[0] = np.sum(residual_h + residual_a) + (values["mu"] - MU_PRIOR_MEAN) / (MU_PRIOR_SD ** 2)
    grad[slices["attack"]] = data["basis"].T @ attack_grad + values["attack_coords"] / (team_prior_sd ** 2)
    grad[slices["defense"]] = data["basis"].T @ defense_grad + values["defense_coords"] / (team_prior_sd ** 2)
    return grad


def numerical_hessian(params, data, team_prior_sd=TEAM_PRIOR_SD):
    n_params = len(params)
    hessian = np.zeros((n_params, n_params))

    # central differences of the gradient give the 95x95 Hessian at the MAP
    for j in range(n_params):
        step = HESSIAN_STEP * max(1.0, abs(params[j]))
        upper = params.copy()
        lower = params.copy()
        upper[j] += step
        lower[j] -= step
        hessian[:, j] = (
            posterior_gradient(upper, data, team_prior_sd) -
            posterior_gradient(lower, data, team_prior_sd)
        ) / (2.0 * step)

    return 0.5 * (hessian + hessian.T)


def fit_map_laplace(matches, team_prior_sd=TEAM_PRIOR_SD):
    data = build_model_data(matches)
    slices = data["slices"]
    initial = np.zeros(slices["n_params"])
    mean_goals = (np.sum(data["h_goals"]) + np.sum(data["a_goals"])) / (2.0 * len(matches))
    initial[0] = math.log(mean_goals)

    res = minimize(
        negative_log_posterior,
        initial,
        args=(data, team_prior_sd),
        jac=posterior_gradient,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-7}
    )

    map_params = res.x
    gradient = posterior_gradient(map_params, data, team_prior_sd)
    hessian = numerical_hessian(map_params, data, team_prior_sd)
    eigenvalues = np.linalg.eigvalsh(hessian)
    covariance = np.linalg.inv(hessian)
    covariance = 0.5 * (covariance + covariance.T)

    return {
        "team_names": data["team_names"],
        "basis": data["basis"],
        "slices": slices,
        "team_prior_sd": float(team_prior_sd),
        "map_params": map_params,
        "covariance": covariance,
        "hessian": hessian,
        "eigenvalues": eigenvalues,
        "optimizer_success": bool(res.success),
        "optimizer_iterations": int(res.nit),
        "map_nlp": float(res.fun),
        "gradient_max_abs": float(np.max(np.abs(gradient)))
    }


def team_posterior_summary(state):
    slices = state["slices"]
    basis = state["basis"]
    values = unpack_params(state["map_params"], state)
    covariance = state["covariance"]
    n_teams = len(state["team_names"])

    # project the 47-dim Helmert covariance blocks back to the 48 teams
    attack_cov = basis @ covariance[slices["attack"], slices["attack"]] @ basis.T
    defense_cov = basis @ covariance[slices["defense"], slices["defense"]] @ basis.T
    attack_sd = np.sqrt(np.maximum(np.diag(attack_cov), 0.0))
    defense_sd = np.sqrt(np.maximum(np.diag(defense_cov), 0.0))

    attack_order = np.argsort(-values["attack"])
    defense_order = np.argsort(-values["defense"])
    attack_rank = np.empty(n_teams, dtype=int)
    defense_rank = np.empty(n_teams, dtype=int)
    attack_rank[attack_order] = np.arange(1, n_teams + 1)
    defense_rank[defense_order] = np.arange(1, n_teams + 1)

    rows = []
    for i, team in enumerate(state["team_names"]):
        rows.append({
            "team": team,
            "attack_rank": int(attack_rank[i]),
            "attack_map": float(values["attack"][i]),
            "attack_sd": float(attack_sd[i]),
            "attack_low90": float(values["attack"][i] - Z_90 * attack_sd[i]),
            "attack_high90": float(values["attack"][i] + Z_90 * attack_sd[i]),
            "defense_rank": int(defense_rank[i]),
            "defense_strength_map": float(values["defense"][i]),
            "defense_strength_sd": float(defense_sd[i]),
            "defense_low90": float(values["defense"][i] - Z_90 * defense_sd[i]),
            "defense_high90": float(values["defense"][i] + Z_90 * defense_sd[i])
        })

    return rows


def match_lambdas(home_team, away_team, params, state):
    values = unpack_params(params, state)
    team_to_idx = {name: i for i, name in enumerate(state["team_names"])}
    home_idx = team_to_idx[home_team]
    away_idx = team_to_idx[away_team]

    lh = math.exp(values["mu"] + values["attack"][home_idx] - values["defense"][away_idx])
    la = math.exp(values["mu"] + values["attack"][away_idx] - values["defense"][home_idx])
    return lh, la


def save_posterior_state(path, state):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        team_names=np.array(state["team_names"], dtype="U64"),
        basis=state["basis"],
        map_params=state["map_params"],
        covariance=state["covariance"],
        hessian=state["hessian"],
        eigenvalues=state["eigenvalues"],
        team_prior_sd=np.array(state["team_prior_sd"]),
        cutoff_match=np.array(state.get("cutoff_match", -1)),
        n_matches=np.array(state.get("n_matches", -1))
    )


def load_posterior_state(path):
    with np.load(path, allow_pickle=False) as saved:
        team_names = saved["team_names"].tolist()
        state = {
            "team_names": team_names,
            "basis": saved["basis"],
            "map_params": saved["map_params"],
            "covariance": saved["covariance"],
            "hessian": saved["hessian"],
            "eigenvalues": saved["eigenvalues"],
            "team_prior_sd": float(saved["team_prior_sd"]),
            "cutoff_match": int(saved["cutoff_match"]),
            "n_matches": int(saved["n_matches"])
        }

    state["slices"] = parameter_slices(len(team_names))
    return state