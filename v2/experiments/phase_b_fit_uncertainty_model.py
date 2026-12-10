"""
Soccer model v2 Phase B uncertainty fit.
Fits the 95-parameter Poisson MAP + Laplace posterior after the group stage.
Date: December 2026
"""

import csv
import math
import os
import numpy as np

from v2.src.load_data import load_matches, matches_before
from v2.src.model import (
    TEAM_PRIOR_SD,
    Z_90,
    build_model_data,
    fit_map_laplace,
    negative_log_posterior,
    posterior_gradient,
    save_posterior_state,
    team_posterior_summary,
    unpack_params
)


CUTOFF_MATCH = 72
RANDOM_SEED = 2026

V2_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_DIR = os.path.join(V2_DIR, "results", "tables")
SUMMARY_PATH = os.path.join(TABLE_DIR, "uncertainty_model_summary.csv")
TEAM_PATH = os.path.join(TABLE_DIR, "team_posterior_summary.csv")
STATE_PATH = os.path.join(V2_DIR, "results", "uncertainty_model_state.npz")


def count_team_matches(matches):
    counts = {}
    for m in matches:
        counts[m["home"]] = counts.get(m["home"], 0) + 1
        counts[m["away"]] = counts.get(m["away"], 0) + 1
    return counts


def gradient_check(params, data):
    rng = np.random.default_rng(RANDOM_SEED)
    max_err = 0.0

    # spot-check the analytic gradient along 10 random unit directions
    for _ in range(10):
        d = rng.normal(size=len(params))
        d = d / np.linalg.norm(d)
        step = 1e-6
        numeric = (negative_log_posterior(params + step * d, data) - negative_log_posterior(params - step * d, data)) / (2.0 * step)
        analytic = float(posterior_gradient(params, data) @ d)
        max_err = max(max_err, abs(numeric - analytic))

    return max_err


def build_team_rows(matches, state):
    counts = count_team_matches(matches)
    rows = team_posterior_summary(state)

    for row in rows:
        row["matches_played"] = counts[row["team"]]
        row["attack_multiplier_map"] = math.exp(row["attack_map"])
        row["goals_allowed_multiplier_map"] = math.exp(-row["defense_strength_map"])

    field_order = [
        "team", "matches_played", "attack_rank", "attack_map", "attack_sd",
        "attack_low90", "attack_high90", "attack_multiplier_map",
        "defense_rank", "defense_strength_map", "defense_strength_sd",
        "defense_low90", "defense_high90", "goals_allowed_multiplier_map"
    ]

    return [
        {
            key: round(float(row[key]), 6) if isinstance(row[key], (float, np.floating)) else row[key]
            for key in field_order
        }
        for row in rows
    ]


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    print("=== Phase B: MAP + Laplace Posterior Fit ===")

    matches = matches_before(load_matches(), CUTOFF_MATCH)
    data = build_model_data(matches)
    state = fit_map_laplace(matches, team_prior_sd=TEAM_PRIOR_SD)
    state["cutoff_match"] = CUTOFF_MATCH
    state["n_matches"] = len(matches)

    values = unpack_params(state["map_params"], state)
    grad_err = gradient_check(state["map_params"], data)
    inv_err = float(np.max(np.abs(state["hessian"] @ state["covariance"] - np.eye(len(state["map_params"])))))
    mu_sd = math.sqrt(state["covariance"][0, 0])
    eigs = state["eigenvalues"]

    summary = [{
        "cutoff_match": CUTOFF_MATCH,
        "n_matches": len(matches),
        "n_teams": len(state["team_names"]),
        "n_parameters": len(state["map_params"]),
        "team_prior_sd": TEAM_PRIOR_SD,
        "optimizer_iterations": state["optimizer_iterations"],
        "map_nlp": round(state["map_nlp"], 6),
        "gradient_max_abs": round(state["gradient_max_abs"], 10),
        "gradient_check_error": round(grad_err, 10),
        "mu_map": round(values["mu"], 6),
        "mu_sd": round(mu_sd, 6),
        "global_rate_map": round(math.exp(values["mu"]), 6),
        "global_rate_low90": round(math.exp(values["mu"] - Z_90 * mu_sd), 6),
        "global_rate_high90": round(math.exp(values["mu"] + Z_90 * mu_sd), 6),
        "hessian_min_eigenvalue": round(float(eigs[0]), 6),
        "hessian_max_eigenvalue": round(float(eigs[-1]), 6),
        "hessian_condition_number": round(float(eigs[-1] / eigs[0]), 4),
        "covariance_inverse_error": round(inv_err, 16)
    }]

    team_rows = build_team_rows(matches, state)

    # save the MAP vector and 95x95 covariance so later scripts share the exact same posterior
    write_csv(SUMMARY_PATH, summary)
    write_csv(TEAM_PATH, team_rows)
    save_posterior_state(STATE_PATH, state)

    res = summary[0]
    print(f"  matches: {res['n_matches']} | teams: {res['n_teams']} | params: {res['n_parameters']} (prior sd = {TEAM_PRIOR_SD})")
    print(f"  L-BFGS-B iterations: {res['optimizer_iterations']} | max |grad|: {res['gradient_max_abs']:.2e} | check err: {grad_err:.2e}")
    print(f"  global rate: {res['global_rate_map']:.4f} [{res['global_rate_low90']:.4f}, {res['global_rate_high90']:.4f}]")
    print(f"  Hessian eigenvalues: {res['hessian_min_eigenvalue']:.2f} to {res['hessian_max_eigenvalue']:.2f} (cond {res['hessian_condition_number']:.1f})")
    print(f"  covariance inverse error: {inv_err:.2e}")
    print("  saved posterior tables and state.")