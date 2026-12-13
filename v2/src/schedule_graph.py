"""
Soccer model v2 candidate schedule graph.
Builds unplayed neutral-venue pairings from completed matches.
Date: December 2026
"""


def canonical_pair(team_a, team_b):
    return tuple(sorted((team_a, team_b)))


def played_pair_counts(matches):
    counts = {}

    for m in matches:
        pair = canonical_pair(m["home"], m["away"])
        counts[pair] = counts.get(pair, 0) + 1

    return counts


def unplayed_pairs(team_names, matches):
    played = played_pair_counts(matches)
    pairs = []

    # each missing graph edge is one possible extra neutral match
    for i, team_a in enumerate(team_names):
        for team_b in team_names[i + 1:]:
            pair = canonical_pair(team_a, team_b)

            if pair not in played:
                pairs.append({
                    "team_a": pair[0],
                    "team_b": pair[1]
                })

    return pairs