"""
Soccer model v2 Phase C EIG ranking.
Ranks all 1,056 unplayed pairs by expected full-scoreline information gain.
Date: December 2026
"""

import csv
import math
import os
import numpy as np

from v2.src.information_gain import (
    candidate_information,
    draw_laplace_samples,
    posterior_effects
)
from v2.src.load_data import load_matches, load_target_fixtures, matches_before
from v2.src.model import load_posterior_state, match_lambdas
from v2.src.schedule_graph import unplayed_pairs


CUTOFF_MATCH = 72
N_POSTERIOR_SAMPLES = 6000
MAX_EXACT_GOALS = 12
RANDOM_SEED = 2026
TOP_SET_SIZE = 20
TAIL_FIELD = f"tail_probability_{MAX_EXACT_GOALS + 1}plus"

V2_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE_PATH = os.path.join(V2_DIR, "results", "uncertainty_model_state.npz")
TABLE_DIR = os.path.join(V2_DIR, "results", "tables")
RANKING_PATH = os.path.join(TABLE_DIR, "candidate_match_eig_ranking.csv")
SUMMARY_PATH = os.path.join(TABLE_DIR, "candidate_match_eig_summary.csv")


def rank_rows(rows):
    ordered = sorted(rows, key=lambda row: (-row["eig_nats"], row["team_a"], row["team_b"]))
    for rank, row in enumerate(ordered, start=1):
        row["rank"] = rank

    # rank the two independent halves separately to verify Monte Carlo stability
    for h in (1, 2):
        key = f"eig_half_{h}"
        half_order = sorted(rows, key=lambda row: (-row[key], row["team_a"], row["team_b"]))
        for rank, row in enumerate(half_order, start=1):
            row[f"rank_half_{h}"] = rank

    return ordered


def split_half_stability(rows):
    r1 = np.array([row["rank_half_1"] for row in rows], dtype=float)
    r2 = np.array([row["rank_half_2"] for row in rows], dtype=float)
    corr = float(np.corrcoef(r1, r2)[0, 1])
    top1 = set(np.argsort(r1)[:TOP_SET_SIZE])
    top2 = set(np.argsort(r2)[:TOP_SET_SIZE])
    overlap = len(top1 & top2) / TOP_SET_SIZE
    return corr, overlap


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields = fieldnames or list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    print("=== Phase C: Full-Scoreline EIG Ranking ===")

    matches = matches_before(load_matches(), CUTOFF_MATCH)
    target_fixtures = load_target_fixtures()
    state = load_posterior_state(STATE_PATH)
    pairs = unplayed_pairs(state["team_names"], matches)
    team_to_idx = {team: i for i, team in enumerate(state["team_names"])}
    target_teams = set([f["home"] for f in target_fixtures] + [f["away"] for f in target_fixtures])

    # evaluate every candidate pair on the same posterior draws so rankings are directly comparable
    samples = draw_laplace_samples(state, N_POSTERIOR_SAMPLES, RANDOM_SEED)
    effects = posterior_effects(samples, state)
    rows = []

    for i, pair in enumerate(pairs, start=1):
        team_a, team_b = pair["team_a"], pair["team_b"]
        info = candidate_information(team_to_idx[team_a], team_to_idx[team_b], effects, MAX_EXACT_GOALS)
        map_la, map_lb = match_lambdas(team_a, team_b, state["map_params"], state)

        rows.append({
            "team_a": team_a,
            "team_b": team_b,
            "target_teams_in_match": int(team_a in target_teams) + int(team_b in target_teams),
            "map_lambda_a": map_la,
            "map_lambda_b": map_lb,
            "posterior_mean_total_goals": info["posterior_mean_total_goals"],
            "sd_log_lambda_a": info["sd_log_lambda_a"],
            "sd_log_lambda_b": info["sd_log_lambda_b"],
            "corr_log_lambdas": info["corr_log_lambdas"],
            "eig_nats": info["eig_nats"],
            "eig_bits": info["eig_nats"] / math.log(2.0),
            "predictive_entropy": info["predictive_entropy"],
            "mean_conditional_entropy": info["mean_conditional_entropy"],
            TAIL_FIELD: info["tail_probability"],
            "eig_half_1": info["eig_half_1"],
            "eig_half_2": info["eig_half_2"]
        })

        if i % 250 == 0:
            print(f"  scored {i}/{len(pairs)} pairs...")

    rows = rank_rows(rows)
    half_corr, top_overlap = split_half_stability(rows)

    fieldnames = [
        "rank", "team_a", "team_b", "target_teams_in_match",
        "map_lambda_a", "map_lambda_b", "posterior_mean_total_goals",
        "sd_log_lambda_a", "sd_log_lambda_b", "corr_log_lambdas",
        "eig_nats", "eig_bits", "predictive_entropy",
        "mean_conditional_entropy", TAIL_FIELD, "rank_half_1", "rank_half_2"
    ]
    rounded_rows = [
        {
            key: round(float(row[key]), 6) if isinstance(row[key], (float, np.floating)) else row[key]
            for key in fieldnames
        }
        for row in rows
    ]

    eig_values = np.array([row["eig_nats"] for row in rows])
    top = rows[0]
    summary_rows = [{
        "cutoff_match": CUTOFF_MATCH,
        "n_candidates": len(rows),
        "n_posterior_samples": N_POSTERIOR_SAMPLES,
        "max_exact_goals": MAX_EXACT_GOALS,
        "random_seed": RANDOM_SEED,
        "top_team_a": top["team_a"],
        "top_team_b": top["team_b"],
        "top_eig_nats": round(top["eig_nats"], 6),
        "top_eig_bits": round(top["eig_bits"], 6),
        "median_eig_bits": round(float(np.median(eig_values)) / math.log(2.0), 6),
        "split_half_rank_correlation": round(half_corr, 6),
        "split_half_top20_overlap": round(top_overlap, 4),
        "max_tail_probability": round(max(row[TAIL_FIELD] for row in rows), 6)
    }]

    write_csv(RANKING_PATH, rounded_rows, fieldnames)
    write_csv(SUMMARY_PATH, summary_rows)

    print("\n--- Top 10 Full-Scoreline EIG Matches ---")
    print("  Rank | Candidate match | EIG (bits) | Mean goals | Tail 13+")
    for row in rounded_rows[:10]:
        print(
            f"  {row['rank']:4d} | {row['team_a']} vs {row['team_b']} | "
            f"{row['eig_bits']:.4f} | {row['posterior_mean_total_goals']:.2f} | {row[TAIL_FIELD] * 100:.2f}%"
        )

    print(f"\n  split-half rank corr: {half_corr:.4f} | top-20 overlap: {top_overlap * 100:.1f}%")
    print(f"  max 13+ tail prob:    {summary_rows[0]['max_tail_probability'] * 100:.3f}%")
    print("  saved EIG ranking tables.")