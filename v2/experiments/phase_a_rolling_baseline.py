"""
Soccer model v2 Phase A rolling baseline.
Refits the v1.6.5 model before each match using only completed earlier results.
Date: November 2026
"""

import csv
import math
import os

from v2.src.baseline import fit_baseline, predict_match
from v2.src.evaluation import actual_outcome, brier_score, log_loss
from v2.src.load_data import load_matches


N_TEAMS = 48
FINAL_GROUP_START = 49
GROUP_STAGE_END = 72
OUTCOME_LABELS = ["H", "A", "D"]
UNIFORM_BRIER = 2.0 / 3.0
UNIFORM_LOG_LOSS = math.log(3.0)

V2_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_DIR = os.path.join(V2_DIR, "results", "tables")
PREDICTIONS_PATH = os.path.join(TABLE_DIR, "rolling_baseline_predictions.csv")
SUMMARY_PATH = os.path.join(TABLE_DIR, "rolling_baseline_summary.csv")


def first_complete_prefix(matches):
    seen_teams = set()
    # start evaluating only after every team has played at least one match
    for i, m in enumerate(matches):
        seen_teams.add(m["home"])
        seen_teams.add(m["away"])
        if len(seen_teams) == N_TEAMS:
            return i + 1
    raise ValueError("Not all 48 teams appear in the match data")


def training_cutoff(match_no):
    # final group matches kick off in simultaneous pairs, so the second cannot see the first
    if FINAL_GROUP_START <= match_no <= GROUP_STAGE_END and match_no % 2 == 0:
        return match_no - 2
    return match_no - 1


def run_rolling_baseline(matches):
    start_idx = first_complete_prefix(matches)
    rows = []

    for i in range(start_idx, len(matches)):
        target = matches[i]
        cutoff = training_cutoff(target["match_no"])
        train_matches = matches[:cutoff]

        model = fit_baseline(train_matches)
        pred = predict_match(target["home"], target["away"], model)
        probs = pred["probs"]
        predicted_result = OUTCOME_LABELS[max(range(3), key=lambda idx: probs[idx])]
        actual_idx = actual_outcome(target["h_goals"], target["a_goals"])
        rho_boundary = abs(model["rho"] - model["safe_rho_upper"]) < 1e-4

        rows.append({
            "match_no": target["match_no"],
            "stage": target["stage"],
            "train_matches": len(train_matches),
            "home": target["home"],
            "away": target["away"],
            "h_goals": target["h_goals"],
            "a_goals": target["a_goals"],
            "actual_result": target["result"],
            "predicted_result": predicted_result,
            "correct": int(predicted_result == target["result"]),
            "p_home": round(float(probs[0]), 6),
            "p_away": round(float(probs[1]), 6),
            "p_draw": round(float(probs[2]), 6),
            "actual_prob": round(float(probs[actual_idx]), 6),
            "brier": round(float(brier_score(probs, target["h_goals"], target["a_goals"])), 6),
            "log_loss": round(float(log_loss(probs, target["h_goals"], target["a_goals"])), 6),
            "global_lambda": round(float(model["global_lambda"]), 6),
            "rho": round(float(model["rho"]), 6),
            "rho_status": "UPPER_BOUND" if rho_boundary else "INTERIOR",
            "converged_round": model["converged_round"],
            "top_score": f"{pred['top_score'][0]}-{pred['top_score'][1]}",
            "top_score_prob": round(float(pred["top_score_prob"]), 6)
        })

    return start_idx, rows


def summarize_rows(rows):
    groups = [
        ("overall", rows),
        ("group", [r for r in rows if r["stage"] == "group"]),
        ("knockout", [r for r in rows if r["stage"] != "group"])
    ]
    summary = []

    for sample, selected in groups:
        n_matches = len(selected)
        mean_brier = sum(r["brier"] for r in selected) / n_matches
        mean_log_loss = sum(r["log_loss"] for r in selected) / n_matches
        accuracy = sum(r["correct"] for r in selected) / n_matches
        boundary_rate = sum(r["rho_status"] == "UPPER_BOUND" for r in selected) / n_matches

        summary.append({
            "sample": sample,
            "n_matches": n_matches,
            "first_match": selected[0]["match_no"],
            "last_match": selected[-1]["match_no"],
            "mean_brier": round(mean_brier, 6),
            "uniform_brier": round(UNIFORM_BRIER, 6),
            "mean_log_loss": round(mean_log_loss, 6),
            "uniform_log_loss": round(UNIFORM_LOG_LOSS, 6),
            "accuracy": round(accuracy, 6),
            "rho_boundary_rate": round(boundary_rate, 6)
        })

    return summary


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    print("=== Phase A: Rolling Baseline ===")

    matches = load_matches()
    start_idx, rows = run_rolling_baseline(matches)
    summary = summarize_rows(rows)

    write_csv(PREDICTIONS_PATH, rows)
    write_csv(SUMMARY_PATH, summary)

    overall, group, knockout = summary[0], summary[1], summary[2]
    boundary_count = sum(r["rho_status"] == "UPPER_BOUND" for r in rows)

    print(f"  evaluated matches {rows[0]['match_no']} to {rows[-1]['match_no']} ({len(rows)} forecasts)")
    print(f"  overall:  Brier {overall['mean_brier']:.4f} | Log loss {overall['mean_log_loss']:.4f} | Acc {overall['accuracy'] * 100:.1f}%")
    print(f"  group:    Brier {group['mean_brier']:.4f} | Log loss {group['mean_log_loss']:.4f} | Acc {group['accuracy'] * 100:.1f}%")
    print(f"  knockout: Brier {knockout['mean_brier']:.4f} | Log loss {knockout['mean_log_loss']:.4f} | Acc {knockout['accuracy'] * 100:.1f}%")
    print(f"  uniform:  Brier {UNIFORM_BRIER:.4f} | Log loss {UNIFORM_LOG_LOSS:.4f}")
    print(f"  rho hit upper bound: {boundary_count}/{len(rows)} ({overall['rho_boundary_rate'] * 100:.1f}% overall, {knockout['rho_boundary_rate'] * 100:.1f}% knockout)")
    print("  saved rolling baseline tables.")
