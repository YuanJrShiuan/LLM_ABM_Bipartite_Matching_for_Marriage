"""
Axtell-Kimbrough decentralized matching
================================

Randomly activate agents, search preferred alternatives, form temporary
engagements, and lock pairs with a fixed probability.

Usage
----
.. code-block:: bash

    cd China_Market_Simulation
    python axtell_matching.py \
      --input outputs/dyadic_scores.json \
      --lock-prob 0.05 \
      --periods 500 \
      --iterations 100 \
      --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from gs_matching import compute_mutual_mean_score, compute_score_tied_stats, count_score_blocking_pairs
except ImportError:  # imported as China_Market_Simulation.axtell_matching
    from .gs_matching import compute_mutual_mean_score, compute_score_tied_stats, count_score_blocking_pairs


# Data loading.

def load_scores(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"Expected a JSON array, got {type(data).__name__}")
    return data


# Preference construction, aligned with gs_matching.

def build_strict_rankings(
    records: list[dict[str, Any]],
    rng: random.Random | None = None,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Sort by llm_score descending, with deterministic or randomized ties."""
    by_evaluator: dict[str, list[tuple[str, float]]] = {}
    for r in records:
        eid = r["evaluator_id"]
        by_evaluator.setdefault(eid, []).append((r["candidate_id"], float(r["llm_score"])))

    men_prefs: dict[str, list[str]] = {}
    women_prefs: dict[str, list[str]] = {}

    for eid, pairs in by_evaluator.items():
        if rng is not None:
            pairs.sort(key=lambda x: -x[1])
            grouped: list[list[str]] = []
            cur_score, cur_group = None, []
            for cid, score in pairs:
                if score != cur_score:
                    if cur_group: grouped.append(cur_group)
                    cur_group, cur_score = [cid], score
                else:
                    cur_group.append(cid)
            if cur_group: grouped.append(cur_group)
            ranked: list[str] = []
            for g in grouped:
                rng.shuffle(g)
                ranked.extend(g)
        else:
            pairs.sort(key=lambda x: (-x[1], x[0]))
            ranked = [cid for cid, _ in pairs]

        if eid.startswith("M_"):
            men_prefs[eid] = ranked
        else:
            women_prefs[eid] = ranked

    return men_prefs, women_prefs


# Axtell-Kimbrough core.

def axtell_kimbrough(
    men: list[str],
    women: list[str],
    men_prefs: dict[str, list[str]],
    women_prefs: dict[str, list[str]],
    total_periods: int,
    lock_prob: float,
    rng: random.Random,
) -> dict[str, Any]:
    """Run one Axtell-Kimbrough decentralized matching simulation.

    Return detailed outcomes and period-level histories.
    """
    all_agents = men + women
    n_agents = len(all_agents)

    # Precompute rank maps.
    # pref_map[mid] = list of w..., rank_map[mid][wid] = 0-based rank
    pref_map: dict[str, list[str]] = {}
    rank_map: dict[str, dict[str, int]] = {}

    for mid in men:
        pref_map[mid] = men_prefs[mid]
        rank_map[mid] = {wid: i for i, wid in enumerate(men_prefs[mid])}
    for wid in women:
        pref_map[wid] = women_prefs[wid]
        rank_map[wid] = {mid: i for i, mid in enumerate(women_prefs[wid])}

    # Initialize state.
    status: dict[str, str] = {a: "Single" for a in all_agents}    # Single | Engaged | Matched
    partner: dict[str, str | None] = {a: None for a in all_agents}
    match_type: dict[str, str | None] = {a: None for a in all_agents}  # None | Engaged | Matched

    # Tracking.
    period_stats: list[dict[str, int]] = []
    n_singles_history: list[int] = []
    n_engaged_history: list[int] = []
    n_matched_history: list[int] = []
    proposal_count = 0
    accept_count = 0

    for period in range(1, total_periods + 1):
        # Activate n_agents times per period.
        for _ in range(n_agents):
            # Agents not permanently matched can be activated.
            active_pool = [a for a in all_agents if match_type[a] != "Matched"]
            if not active_pool:
                break

            a_active = rng.choice(active_pool)

            # Build the search set.
            if partner[a_active] is None:
                candidate_list = pref_map[a_active]
            else:
                current = partner[a_active]
                r_current = rank_map[a_active][current]
                candidate_list = pref_map[a_active][:r_current]  # Search only candidates preferred to the current partner.

            if not candidate_list:
                continue

            for target in candidate_list:
                if match_type[target] == "Matched":
                    continue
                proposal_count += 1

                target_accepts = False

                if partner[target] is None:
                    target_accepts = True
                else:
                    current_target_partner = partner[target]
                    rank_new = rank_map[target].get(a_active, 10**9)
                    rank_old = rank_map[target].get(current_target_partner, 10**9)
                    if rank_new < rank_old:
                        target_accepts = True

                if target_accepts:
                    accept_count += 1
                    # Break the target's previous temporary relationship.
                    if partner[target] is not None:
                        old = partner[target]
                        status[old] = "Single"
                        partner[old] = None
                        match_type[old] = None

                    # Break the active agent's previous temporary relationship.
                    if partner[a_active] is not None:
                        old = partner[a_active]
                        status[old] = "Single"
                        partner[old] = None
                        match_type[old] = None

                    # Form a new temporary engagement.
                    status[a_active] = "Engaged"
                    partner[a_active] = target
                    match_type[a_active] = "Engaged"

                    status[target] = "Engaged"
                    partner[target] = a_active
                    match_type[target] = "Engaged"

                    break  # A successful engagement ends this activation.

        # End of period: lock temporary pairs.
        seen_pairs: set[tuple[str, str]] = set()

        for agent in all_agents:
            if match_type[agent] == "Engaged":
                p = partner[agent]
                if p is None:
                    continue
                pair_key = tuple(sorted([agent, p]))
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                if rng.random() < lock_prob:
                    status[agent] = "Matched"
                    status[p] = "Matched"
                    match_type[agent] = "Matched"
                    match_type[p] = "Matched"

        # Record period statistics.
        n_single = sum(1 for a in all_agents if status[a] == "Single")
        n_engaged = sum(1 for a in all_agents if status[a] == "Engaged")
        n_matched = sum(1 for a in all_agents if status[a] == "Matched")
        n_singles_history.append(n_single)
        n_engaged_history.append(n_engaged)
        n_matched_history.append(n_matched)

    # Collect final outcomes.
    final_pairs: set[tuple[str, str]] = set()
    permanent_pairs: set[tuple[str, str]] = set()
    temp_pairs: set[tuple[str, str]] = set()

    for a in all_agents:
        p = partner[a]
        if p is None:
            continue
        pair_key = (a, p) if a < p else (p, a)
        if pair_key in final_pairs:
            continue
        final_pairs.add(pair_key)

        if match_type[a] == "Matched" and match_type[p] == "Matched":
            permanent_pairs.add((a, p))
        elif match_type[a] == "Engaged" and match_type[p] == "Engaged":
            temp_pairs.add((a, p))

    n_permanent_matched_final = sum(1 for a in all_agents if status[a] == "Matched")
    n_single_final = sum(1 for a in all_agents if status[a] == "Single")
    n_matched_final = n_agents - n_single_final

    def _pairs_to_matching(pairs):
        """Convert {(a, b), ...} to {man_id: woman_id}."""
        out = {}
        for x, y in pairs:
            if x.startswith("M_"): out[x] = y
            else: out[y] = x
        return out

    return {
        "total_periods": total_periods,
        "lock_prob": lock_prob,
        "n_permanent_pairs": len(permanent_pairs),
        "n_temp_pairs": len(temp_pairs),
        "n_matched_agents": n_matched_final,
        "n_permanent_matched_agents": n_permanent_matched_final,
        "n_single_agents": n_single_final,
        "total_proposals": proposal_count,
        "total_accepts": accept_count,
        "acceptance_rate": round(accept_count / proposal_count, 6) if proposal_count else None,
        "first_full_match_period": next(
            (i for i, (single, engaged, matched) in enumerate(
                zip(n_singles_history, n_engaged_history, n_matched_history), 1
            ) if engaged + matched == n_agents),
            None,
        ),
        "first_full_permanent_period": next(
            (i for i, matched in enumerate(n_matched_history, 1) if matched == n_agents),
            None,
        ),
        "permanent_matching": _pairs_to_matching(permanent_pairs),
        "temp_matching": _pairs_to_matching(temp_pairs),
        "all_matching": _pairs_to_matching(final_pairs),
        "singles": sorted([a for a in all_agents if status[a] == "Single"]),
        "history": {
            "single": n_singles_history,
            "engaged": n_engaged_history,
            "matched": n_matched_history,
        },
    }


# Metrics.

def compute_rank_stats(
    matching: dict[str, str],
    men_prefs: dict[str, list[str]],
    women_prefs: dict[str, list[str]],
) -> tuple[float, float]:
    """Return (men_mean_rank, women_mean_rank)."""
    m_rank = {m: {w: i for i, w in enumerate(prefs)} for m, prefs in men_prefs.items()}
    w_rank = {w: {m: i for i, m in enumerate(prefs)} for w, prefs in women_prefs.items()}

    if not matching:
        return 0.0, 0.0

    m_ranks = [m_rank[m][w] + 1 for m, w in matching.items()]
    w_to_m = {w: m for m, w in matching.items()}
    w_ranks = [w_rank[w][w_to_m[w]] + 1 for w in w_to_m]

    return (
        round(sum(m_ranks) / len(m_ranks), 2) if m_ranks else 0.0,
        round(sum(w_ranks) / len(w_ranks), 2) if w_ranks else 0.0,
    )


# CLI.

def main() -> None:
    ap = argparse.ArgumentParser(description="Axtell-Kimbrough decentralized matching")
    ap.add_argument("--input", type=str, required=True)
    ap.add_argument("--output-dir", type=str, default=None)
    ap.add_argument("--lock-prob", type=float, default=0.05,
                    help="Per-period lock probability; default 0.05")
    ap.add_argument("--periods", type=int, default=500,
                    help="Number of periods; default 500")
    ap.add_argument("--iterations", type=int, default=100,
                    help="Independent simulation runs; default 100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--random-ties", action="store_true",
                    help="Randomize score ties")

    args = ap.parse_args()

    if not Path(args.input).exists():
        print(f"Error: file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading: {args.input}")
    records = load_scores(args.input)
    print(f"  {len(records)} records")

    # Count score ties.
    by_eval: dict[str, list[float]] = {}
    for r in records:
        by_eval.setdefault(r["evaluator_id"], []).append(float(r["llm_score"]))
    n_ties = sum(1 for s in by_eval.values() if len(set(s)) < len(s))
    print(f"  Evaluators with score ties: {n_ties}/{len(by_eval)}")
    print(f"  Tie-breaking: {'random' if args.random_ties else 'deterministic'}")

    input_path = Path(args.input)
    if args.output_dir is None:
        parent = input_path.parent
        rel = str(parent.relative_to("data")).replace("\\", "/")
        output_dir = str(Path("axtell_results") / rel)
    else:
        output_dir = args.output_dir

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"axtell_lp{args.lock_prob}_p{args.periods}_{input_path.stem}.json"

    # Deterministic preferences for n_men/n_women only.
    det_men, det_women = build_strict_rankings(records, None)

    # Run.
    print(f"\nAxtell-Kimbrough: lock_prob={args.lock_prob}, periods={args.periods}, "
          f"iterations={args.iterations}, seed={args.seed}")
    print(f"{'=' * 55}")

    results: list[dict[str, Any]] = []
    n_matched_hist: list[int] = []
    perm_counts: list[int] = []
    mp_ranks_m: list[float] = []
    mp_ranks_w: list[float] = []
    mutual_scores: list[float] = []
    proposal_counts: list[float] = []
    blocking_counts: list[float] = []
    convergence_periods: list[float] = []

    for i in range(args.iterations):
        iter_rng = random.Random(args.seed + i)

        men_prefs, women_prefs = build_strict_rankings(
            records,
            iter_rng if args.random_ties else None,
        )
        men = sorted(men_prefs.keys())
        women = sorted(women_prefs.keys())

        result = axtell_kimbrough(
            men, women, men_prefs, women_prefs,
            total_periods=args.periods,
            lock_prob=args.lock_prob,
            rng=iter_rng,
        )

        # Compute common quality metrics on all final pairs; permanent counts are reported separately.
        matching = result["all_matching"]
        score_tied_stats = compute_score_tied_stats(matching, records)
        rm = score_tied_stats["men_mean_rank"]
        rw = score_tied_stats["women_mean_rank"]

        results.append(result)
        n_matched_hist.append(result["n_matched_agents"])
        perm_counts.append(result["n_permanent_pairs"])
        mp_ranks_m.append(rm)
        mp_ranks_w.append(rw)
        mutual_scores.append(compute_mutual_mean_score(matching, records) or 0.0)
        proposal_counts.append(result["total_proposals"])
        blocking_counts.append(count_score_blocking_pairs(matching, records))
        if result["first_full_match_period"] is not None:
            convergence_periods.append(result["first_full_match_period"])

        if (i + 1) % 20 == 0 or i == 0:
            print(f"  [{i + 1}/{args.iterations}]  "
                  f"perm_pairs={result['n_permanent_pairs']}/{result['n_temp_pairs']}  "
                  f"singles={result['n_single_agents']}  "
                  f"M_rank={rm:.2f}  W_rank={rw:.2f}")

    # Summarize.
    def _ms(xs):
        m = sum(xs) / len(xs)
        if len(xs) < 2: return round(m, 2), 0.0
        s = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
        return round(m, 2), round(s, 2)

    matched_mean, matched_std = _ms(n_matched_hist)
    perm_mean, perm_std = _ms(perm_counts)
    rm_mean, rm_std = _ms(mp_ranks_m)
    rw_mean, rw_std = _ms(mp_ranks_w)
    mutual_mean, mutual_std = _ms(mutual_scores)
    proposals_mean, proposals_std = _ms(proposal_counts)
    blocking_mean, blocking_std = _ms(blocking_counts)
    convergence_mean, convergence_std = (
        _ms(convergence_periods) if convergence_periods else (None, None)
    )

    # Aggregate history.
    max_t = args.periods
    agg_single = [0.0] * max_t
    agg_engaged = [0.0] * max_t
    agg_matched = [0.0] * max_t
    for r in results:
        h = r["history"]
        for t in range(max_t):
            agg_single[t] += h["single"][t]
            agg_engaged[t] += h["engaged"][t]
            agg_matched[t] += h["matched"][t]
    n_iter = args.iterations
    avg_single = [round(v / n_iter, 2) for v in agg_single]
    avg_engaged = [round(v / n_iter, 2) for v in agg_engaged]
    avg_matched = [round(v / n_iter, 2) for v in agg_matched]

    # Most frequent permanent matching.
    perm_counter: Counter[tuple[tuple[str, str], ...]] = Counter()
    for r in results:
        p = r["permanent_matching"]
        if p:
            perm_counter[tuple(sorted(p.items()))] += 1

    top_perm = perm_counter.most_common(1)

    output: dict[str, Any] = {
        "input": str(input_path),
        "n_men": len(det_men),
        "n_women": len(det_women),
        "lock_prob": args.lock_prob,
        "total_periods": args.periods,
        "n_iterations": args.iterations,
        "base_seed": args.seed,
        "random_ties": args.random_ties,
        "rank_metric": "score_based_tied_rank",
        "blocking_metric": "score_strict_improvement",
        "summary": {
            "mean_permanent_pairs": perm_mean,
            "std_permanent_pairs": perm_std,
            "mean_matched_agents": matched_mean,
            "std_matched_agents": matched_std,
            "mean_men_rank": rm_mean,
            "std_men_rank": rm_std,
            "mean_women_rank": rw_mean,
            "std_women_rank": rw_std,
            "mean_mutual_score": mutual_mean,
            "std_mutual_score": mutual_std,
            "mean_total_proposals": proposals_mean,
            "std_total_proposals": proposals_std,
            "mean_blocking_pairs": blocking_mean,
            "std_blocking_pairs": blocking_std,
            "mean_convergence_period": convergence_mean,
            "std_convergence_period": convergence_std,
            "mean_single_agents": round(len(det_men) + len(det_women) - matched_mean, 2),
            "permanent_pair_rate": round(perm_mean / len(det_men), 4),
            "most_frequent_permanent": {
                "count": top_perm[0][1] if top_perm else 0,
                "matching": dict(top_perm[0][0]) if top_perm else {},
            } if top_perm else None,
            "history_avg": {
                "single": avg_single,
                "engaged": avg_engaged,
                "matched": avg_matched,
            },
        },
    }

    # Include full detail for a single iteration.
    if args.iterations == 1:
        output["detail"] = results[0]

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n  Done!")
    print(f"  Permanent pairs: {perm_mean} +/- {perm_std}")
    print(f"  Matched agents:  {matched_mean} +/- {matched_std}")
    print(f"  M rank (all):    {rm_mean} +/- {rm_std}")
    print(f"  W rank (all):    {rw_mean} +/- {rw_std}")
    print(f"\nSaved result -> {out_path}")


if __name__ == "__main__":
    main()
