"""
Gale-Shapley stable matching
==========================

Supports men-proposing and women-proposing variants.
Optionally randomizes score ties across repeated runs.

Usage
----
.. code-block:: bash

    cd China_Market_Simulation
    # Deterministic tie-breaking by candidate_id
    python gs_matching.py --input outputs/dyadic_scores.json

    # Random tie-breaking over 1000 iterations
    python gs_matching.py --input outputs/dyadic_scores.json --random-ties --iterations 1000 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import deque, Counter
from pathlib import Path
from typing import Any


# Data loading.

def load_scores(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"Expected a JSON array, got {type(data).__name__}")
    return data


# Preference construction.

def build_strict_rankings(
    records: list[dict[str, Any]],
    rng: random.Random | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Convert LLM scores into strict preference rankings.

    Scores are sorted in descending order; higher scores receive better ranks.
    Ties are ordered by candidate_id when rng is None, otherwise shuffled.
    """
    by_evaluator: dict[str, list[tuple[str, float]]] = {}
    for r in records:
        eid = r["evaluator_id"]
        cid = r["candidate_id"]
        by_evaluator.setdefault(eid, []).append((cid, float(r["llm_score"])))

    men_prefs: dict[str, list[str]] = {}
    women_prefs: dict[str, list[str]] = {}

    for eid, pairs in by_evaluator.items():
        if rng is not None:
            # Random tie-breaking: group equal scores, then shuffle within groups.
            pairs.sort(key=lambda x: -x[1])  # Sort by score first.
            grouped: list[list[str]] = []
            current_score = None
            current_group: list[str] = []
            for cid, score in pairs:
                if score != current_score:
                    if current_group:
                        grouped.append(current_group)
                    current_group = [cid]
                    current_score = score
                else:
                    current_group.append(cid)
            if current_group:
                grouped.append(current_group)
            # Shuffle within each tie group.
            ranked = []
            for group in grouped:
                rng.shuffle(group)
                ranked.extend(group)
        else:
            # Deterministic tie-breaking by candidate_id.
            pairs.sort(key=lambda x: (-x[1], x[0]))
            ranked = [cid for cid, _ in pairs]

        if eid.startswith("M_"):
            men_prefs[eid] = ranked
        else:
            women_prefs[eid] = ranked

    return men_prefs, women_prefs


def count_ties(records: list[dict[str, Any]]) -> tuple[int, int]:
    """Return (evaluators with score ties, total evaluators)."""
    by_eval: dict[str, list[float]] = {}
    for r in records:
        by_eval.setdefault(r["evaluator_id"], []).append(float(r["llm_score"]))
    n_ties = sum(1 for scores in by_eval.values() if len(set(scores)) < len(scores))
    return n_ties, len(by_eval)


# -- Gale-Shapley --------------------------------------------------------------

def gale_shapley(
    proposers: list[str],
    receivers: list[str],
    proposer_prefs: dict[str, list[str]],
    receiver_prefs: dict[str, list[str]],
    *,
    return_proposals: bool = False,
) -> dict[str, str] | tuple[dict[str, str], int]:
    """Run the generic Gale-Shapley algorithm and return {proposer_id: receiver_id}."""
    recv_rank: dict[str, dict[str, int]] = {}
    for rid, prefs in receiver_prefs.items():
        recv_rank[rid] = {pid: rank for rank, pid in enumerate(prefs)}

    p_match: dict[str, str | None] = {p: None for p in proposers}
    r_match: dict[str, str | None] = {r: None for r in receivers}
    next_idx: dict[str, int] = {p: 0 for p in proposers}

    queue: deque[str] = deque(sorted(proposers))
    proposal_count = 0

    while queue:
        p = queue.popleft()
        if next_idx[p] >= len(proposer_prefs[p]):
            continue
        r = proposer_prefs[p][next_idx[p]]
        next_idx[p] += 1
        proposal_count += 1

        if r_match[r] is None:
            r_match[r] = p
            p_match[p] = r
        else:
            p_current = r_match[r]
            if recv_rank[r].get(p, 10**9) < recv_rank[r].get(p_current, 10**9):
                p_match[p_current] = None
                queue.append(p_current)
                r_match[r] = p
                p_match[p] = r
            else:
                queue.append(p)

    matching = {p: r for p, r in p_match.items() if r is not None}
    return (matching, proposal_count) if return_proposals else matching


# Stability checks.

def verify_stability(
    matching: dict[str, str],
    proposer_prefs: dict[str, list[str]],
    receiver_prefs: dict[str, list[str]],
) -> list[tuple[str, str]]:
    """Check blocking pairs. matching is {man_id: woman_id}; preferences use male/female directions."""
    w_to_m = {w: m for m, w in matching.items()}
    men_rank = {m: {w: i for i, w in enumerate(prefs)} for m, prefs in proposer_prefs.items()}
    women_rank = {w: {m: i for i, m in enumerate(prefs)} for w, prefs in receiver_prefs.items()}

    blocking: list[tuple[str, str]] = []
    for m in proposer_prefs:
        m_wife = matching.get(m)
        m_wife_rank = men_rank[m].get(m_wife, 10**9)
        for w in proposer_prefs[m]:
            if men_rank[m][w] >= m_wife_rank:
                break
            w_husband = w_to_m.get(w)
            if w_husband is None:
                blocking.append((m, w))
            elif women_rank[w].get(m, 10**9) < women_rank[w].get(w_husband, 10**9):
                blocking.append((m, w))
    return blocking


# Metrics.

def compute_stats(
    matching: dict[str, str],
    men_prefs: dict[str, list[str]],
    women_prefs: dict[str, list[str]],
) -> dict[str, Any]:
    men_rank_lookup = {m: {w: i for i, w in enumerate(prefs)} for m, prefs in men_prefs.items()}
    women_rank_lookup = {w: {m: i for i, m in enumerate(prefs)} for w, prefs in women_prefs.items()}

    m_ranks = [men_rank_lookup[m][matching[m]] + 1 for m in matching]
    w_to_m = {w: m for m, w in matching.items()}
    w_ranks = [women_rank_lookup[w][w_to_m[w]] + 1 for w in w_to_m]

    def _std(xs):
        if len(xs) < 2: return 0.0
        m = sum(xs) / len(xs)
        return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5

    return {
        "men_mean_rank": round(sum(m_ranks) / len(m_ranks), 2),
        "men_std_rank": round(_std([float(r) for r in m_ranks]), 2),
        "women_mean_rank": round(sum(w_ranks) / len(w_ranks), 2),
        "women_std_rank": round(_std([float(r) for r in w_ranks]), 2),
    }


def _score_lookup(records: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    return {
        (str(record["evaluator_id"]), str(record["candidate_id"])):
            float(record["llm_score"])
        for record in records
    }


def compute_score_tied_stats(
    matching: dict[str, str],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute mean rank using original score ties.

    Tied candidates share the best rank in the tie group:
    rank(i, j) = 1 + #{k: score(i, k) > score(i, j)}.
    """
    lookup = _score_lookup(records)
    by_evaluator: dict[str, list[float]] = {}
    for evaluator_id, _candidate_id in lookup:
        by_evaluator.setdefault(evaluator_id, [])
    for (evaluator_id, _candidate_id), score in lookup.items():
        by_evaluator[evaluator_id].append(score)

    m_ranks: list[int] = []
    w_ranks: list[int] = []
    for man, woman in matching.items():
        male_score = lookup[(man, woman)]
        female_score = lookup[(woman, man)]
        m_ranks.append(1 + sum(score > male_score for score in by_evaluator[man]))
        w_ranks.append(1 + sum(score > female_score for score in by_evaluator[woman]))

    def _std(xs: list[float]) -> float:
        if len(xs) < 2:
            return 0.0
        mean = sum(xs) / len(xs)
        return (sum((x - mean) ** 2 for x in xs) / len(xs)) ** 0.5

    return {
        "men_mean_rank": round(sum(m_ranks) / len(m_ranks), 2) if m_ranks else 0.0,
        "men_std_rank": round(_std([float(rank) for rank in m_ranks]), 2),
        "women_mean_rank": round(sum(w_ranks) / len(w_ranks), 2) if w_ranks else 0.0,
        "women_std_rank": round(_std([float(rank) for rank in w_ranks]), 2),
        "rank_metric": "score_based_tied_rank",
    }


def count_score_blocking_pairs(
    matching: dict[str, str],
    records: list[dict[str, Any]],
) -> int:
    """Count blocking pairs by strict score improvement, ignoring tie order."""
    lookup = _score_lookup(records)
    men = sorted({evaluator for evaluator, _candidate in lookup if evaluator.startswith("M")})
    women = sorted({evaluator for evaluator, _candidate in lookup if evaluator.startswith("F")})
    partner: dict[str, str] = {}
    for man, woman in matching.items():
        partner[man] = woman
        partner[woman] = man

    blocking = 0
    for man in men:
        current_woman = partner.get(man)
        current_man_score = (
            lookup[(man, current_woman)] if current_woman is not None else float("-inf")
        )
        for woman in women:
            if current_woman == woman:
                continue
            current_man = partner.get(woman)
            current_woman_score = (
                lookup[(woman, current_man)] if current_man is not None else float("-inf")
            )
            if (
                lookup[(man, woman)] > current_man_score
                and lookup[(woman, man)] > current_woman_score
            ):
                blocking += 1
    return blocking


def compute_mutual_mean_score(
    matching: dict[str, str], records: list[dict[str, Any]]
) -> float | None:
    lookup = _score_lookup(records)
    scores = [
        (lookup[(man, woman)] + lookup[(woman, man)]) / 2.0
        for man, woman in matching.items()
        if (man, woman) in lookup and (woman, man) in lookup
    ]
    return round(sum(scores) / len(scores), 4) if scores else None


# Single GS run.

def run_one(
    records: list[dict[str, Any]],
    rng: random.Random | None,
) -> dict[str, Any]:
    """Run one GS evaluation with men- and women-proposing variants."""
    men_prefs, women_prefs = build_strict_rankings(records, rng)
    men = sorted(men_prefs.keys())
    women = sorted(women_prefs.keys())

    mp, mp_proposals = gale_shapley(
        men, women, men_prefs, women_prefs, return_proposals=True
    )
    wp_swapped, wp_proposals = gale_shapley(
        women, men, women_prefs, men_prefs, return_proposals=True
    )
    wp = {m: w for w, m in wp_swapped.items()}
    mp_blocking = count_score_blocking_pairs(mp, records)
    wp_blocking = count_score_blocking_pairs(wp, records)

    return {
        "men_proposing": {
            "is_stable": len(verify_stability(mp, men_prefs, women_prefs)) == 0,
            "matching": mp,
            "summary": compute_score_tied_stats(mp, records),
            "total_proposals": mp_proposals,
            "matched_agents": 2 * len(mp),
            "single_agents": len(men) + len(women) - 2 * len(mp),
            "permanent_pairs": len(mp),
            "blocking_pairs": mp_blocking,
            "strict_tie_breaking_blocking_pairs": len(verify_stability(mp, men_prefs, women_prefs)),
            "mutual_mean_score": compute_mutual_mean_score(mp, records),
        },
        "women_proposing": {
            "is_stable": len(verify_stability(wp, men_prefs, women_prefs)) == 0,
            "matching": wp,
            "summary": compute_score_tied_stats(wp, records),
            "total_proposals": wp_proposals,
            "matched_agents": 2 * len(wp),
            "single_agents": len(men) + len(women) - 2 * len(wp),
            "permanent_pairs": len(wp),
            "blocking_pairs": wp_blocking,
            "strict_tie_breaking_blocking_pairs": len(verify_stability(wp, men_prefs, women_prefs)),
            "mutual_mean_score": compute_mutual_mean_score(wp, records),
        },
        "is_unique_stable": mp == wp,
    }


# CLI.

def main() -> None:
    ap = argparse.ArgumentParser(description="Gale-Shapley stable matching")
    ap.add_argument("--input", type=str, required=True, help="Path to a dyadic scores JSON file")
    ap.add_argument("--output-dir", type=str, default=None,
                    help="Output directory; defaults to gs_results/")
    ap.add_argument("--random-ties", action="store_true",
                    help="Randomize equal-score ties; otherwise use candidate_id order")
    ap.add_argument("--iterations", type=int, default=1000,
                    help="Number of random tie-breaking iterations; default 1000")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed; default 42")

    args = ap.parse_args()

    if not Path(args.input).exists():
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading: {args.input}")
    records = load_scores(args.input)
    print(f"  {len(records)} records")

    n_ties, n_total = count_ties(records)
    print(f"  Evaluators with llm_score ties: {n_ties}/{n_total}")
    print(f"  Tie-breaking: {'random' if args.random_ties else 'deterministic (candidate_id)'}")

    input_path = Path(args.input)
    if args.output_dir is None:
        parent = input_path.parent
        rel = str(parent.relative_to("data")).replace("\\", "/")
        output_dir = str(Path("gs_results") / rel)
    else:
        output_dir = args.output_dir

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"matching_{input_path.stem}.json"

    # Run.
    if not args.random_ties:
        result = run_one(records, None)
        print(f"\n  Men-Proposing:   stable={result['men_proposing']['is_stable']}  "
              f"M_rank={result['men_proposing']['summary']['men_mean_rank']}  "
              f"W_rank={result['men_proposing']['summary']['women_mean_rank']}")
        print(f"  Women-Proposing: stable={result['women_proposing']['is_stable']}  "
              f"M_rank={result['women_proposing']['summary']['men_mean_rank']}  "
              f"W_rank={result['women_proposing']['summary']['women_mean_rank']}")
        print(f"  Unique stable matching: {'YES' if result['is_unique_stable'] else 'NO'}")

        output: dict[str, Any] = {
            "input": str(input_path),
            "n_men": len(result["men_proposing"]["matching"]),
            "n_women": len(set(result["men_proposing"]["matching"].values())),
            "random_ties": False,
            "rank_metric": "score_based_tied_rank",
            "blocking_metric": "score_strict_improvement",
            **result,
        }
    else:
        seen_mp: Counter[tuple[tuple[str, str], ...]] = Counter()
        seen_wp: Counter[tuple[tuple[str, str], ...]] = Counter()
        mp_ranks_m: list[float] = []
        mp_ranks_w: list[float] = []
        wp_ranks_m: list[float] = []
        wp_ranks_w: list[float] = []
        mp_proposals: list[float] = []
        wp_proposals: list[float] = []
        mp_mutual: list[float] = []
        wp_mutual: list[float] = []
        mp_blocking: list[float] = []
        wp_blocking: list[float] = []
        all_stable = True

        print(f"\n  random tie-breaking x {args.iterations} iterations  (seed={args.seed})")
        for i in range(args.iterations):
            rng = random.Random(args.seed + i)
            result = run_one(records, rng)

            mp_key = tuple(sorted(result["men_proposing"]["matching"].items()))
            wp_key = tuple(sorted(result["women_proposing"]["matching"].items()))
            seen_mp[mp_key] += 1
            seen_wp[wp_key] += 1

            mp_ranks_m.append(result["men_proposing"]["summary"]["men_mean_rank"])
            mp_ranks_w.append(result["men_proposing"]["summary"]["women_mean_rank"])
            wp_ranks_m.append(result["women_proposing"]["summary"]["men_mean_rank"])
            wp_ranks_w.append(result["women_proposing"]["summary"]["women_mean_rank"])
            mp_proposals.append(result["men_proposing"]["total_proposals"])
            wp_proposals.append(result["women_proposing"]["total_proposals"])
            mp_mutual.append(result["men_proposing"]["mutual_mean_score"])
            wp_mutual.append(result["women_proposing"]["mutual_mean_score"])
            mp_blocking.append(result["men_proposing"]["blocking_pairs"])
            wp_blocking.append(result["women_proposing"]["blocking_pairs"])

            if not result["men_proposing"]["is_stable"] or not result["women_proposing"]["is_stable"]:
                all_stable = False

            if (i + 1) % 100 == 0 or i == 0:
                print(f"    [{i + 1}/{args.iterations}]  "
                      f"unique_MP={len(seen_mp)}  unique_WP={len(seen_wp)}")

        def _mean_std(xs):
            m = sum(xs) / len(xs)
            if len(xs) < 2: return round(m, 2), 0.0
            s = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
            return round(m, 2), round(s, 2)

        mp_m_mean, mp_m_std = _mean_std(mp_ranks_m)
        mp_w_mean, mp_w_std = _mean_std(mp_ranks_w)
        wp_m_mean, wp_m_std = _mean_std(wp_ranks_m)
        wp_w_mean, wp_w_std = _mean_std(wp_ranks_w)
        mp_prop_mean, mp_prop_std = _mean_std(mp_proposals)
        wp_prop_mean, wp_prop_std = _mean_std(wp_proposals)
        mp_mutual_mean, mp_mutual_std = _mean_std(mp_mutual)
        wp_mutual_mean, wp_mutual_std = _mean_std(wp_mutual)
        mp_blocking_mean, mp_blocking_std = _mean_std(mp_blocking)
        wp_blocking_mean, wp_blocking_std = _mean_std(wp_blocking)

        top_mp = seen_mp.most_common(1)[0]
        top_wp = seen_wp.most_common(1)[0]

        print(f"\n  Done!")
        print(f"  Men-Proposing:   {len(seen_mp)} matchings  "
              f"M_rank={mp_m_mean}+/-{mp_m_std}  W_rank={mp_w_mean}+/-{mp_w_std}")
        print(f"  Women-Proposing: {len(seen_wp)} matchings  "
              f"M_rank={wp_m_mean}+/-{wp_m_std}  W_rank={wp_w_mean}+/-{wp_w_std}")
        print(f"  All stable: {'YES' if all_stable else 'NO'}")

        output = {
            "input": str(input_path),
            "n_men": len(result["men_proposing"]["matching"]),
            "n_women": len(set(result["men_proposing"]["matching"].values())),
            "random_ties": True,
            "n_iterations": args.iterations,
            "base_seed": args.seed,
            "all_stable": all_stable,
            "rank_metric": "score_based_tied_rank",
            "blocking_metric": "score_strict_improvement",
            "men_proposing": {
                "n_unique_matchings": len(seen_mp),
                "mean_men_rank": mp_m_mean, "std_men_rank": mp_m_std,
                "mean_women_rank": mp_w_mean, "std_women_rank": mp_w_std,
                "mean_total_proposals": mp_prop_mean, "std_total_proposals": mp_prop_std,
                "mean_mutual_score": mp_mutual_mean, "std_mutual_score": mp_mutual_std,
                "matched_agents": len(result["men_proposing"]["matching"]) * 2,
                "single_agents": 0,
                "permanent_pairs": len(result["men_proposing"]["matching"]),
                "mean_blocking_pairs": mp_blocking_mean,
                "std_blocking_pairs": mp_blocking_std,
                "most_frequent": {"count": top_mp[1], "matching": dict(top_mp[0])},
                "matching_counts": {str(k): v for k, v in seen_mp.most_common()},
            },
            "women_proposing": {
                "n_unique_matchings": len(seen_wp),
                "mean_men_rank": wp_m_mean, "std_men_rank": wp_m_std,
                "mean_women_rank": wp_w_mean, "std_women_rank": wp_w_std,
                "mean_total_proposals": wp_prop_mean, "std_total_proposals": wp_prop_std,
                "mean_mutual_score": wp_mutual_mean, "std_mutual_score": wp_mutual_std,
                "matched_agents": len(result["women_proposing"]["matching"]) * 2,
                "single_agents": 0,
                "permanent_pairs": len(result["women_proposing"]["matching"]),
                "mean_blocking_pairs": wp_blocking_mean,
                "std_blocking_pairs": wp_blocking_std,
                "most_frequent": {"count": top_wp[1], "matching": dict(top_wp[0])},
                "matching_counts": {str(k): v for k, v in seen_wp.most_common()},
            },
        }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved result -> {out_path}")


if __name__ == "__main__":
    main()
