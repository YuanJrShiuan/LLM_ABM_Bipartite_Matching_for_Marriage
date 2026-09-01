"""Decentralized matching with local Logistic-UCB agents.

In each round, active agents observe a local opposite-side candidate set,
evaluate newly encountered dyads through a utility provider, propose according
to the selected proposal policy, and update their private acceptance model from
realized accept/reject feedback.

Usage
-----
.. code-block:: bash

    cd China_Market_Simulation
    python -m bandit.bandit_matching \
      --profiles ../examples/demo_profiles.json \
      --utility-provider online \
      --scores ../outputs/demo_score_cache.json \
      --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .agent import (
    CONTEXT_FEATURES,
    DEFAULT_CONTEXT_SETTING,
    Agent,
    fit_pooled_logistic_model,
)
from .utility_provider import (
    CachedScoreProvider,
    OnlineLLMScoreProvider,
    UtilityProvider,
)
from .defaults import (
    DEFAULT_ACCEPTANCE_PRIOR,
    DEFAULT_BETA,
    DEFAULT_CANDIDATE_SET_SIZE,
    DEFAULT_EPSILON_U,
    DEFAULT_LAMBDA_REG,
    DEFAULT_LOCK_PROB,
    DEFAULT_LLM_TEMPERATURE,
    DEFAULT_ONLINE_SCORE_CACHE,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PROFILES_PATH,
    DEFAULT_PROMPTS_PATH,
    DEFAULT_PROPOSAL_COST,
    DEFAULT_PROPOSAL_COST_INCREMENT,
    DEFAULT_PROPOSAL_POLICY,
    DEFAULT_RESERVATION_UTILITY,
    DEFAULT_SWITCHING_COST,
    DEFAULT_TOTAL_ROUNDS,
)

# Public CLI defaults.
DEFAULT_PROFILES = str(DEFAULT_PROFILES_PATH)
DEFAULT_SCORES = str(DEFAULT_ONLINE_SCORE_CACHE)
PROPOSAL_POLICIES = ("bandit_ucb", "utility_only", "random_eligible")


# Data loading.

def load_profiles(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_scores(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_score_lookup(
    records: list[dict[str, Any]],
) -> dict[tuple[str, str], float]:
    """Build a fast ``(evaluator_id, candidate_id) -> llm_score`` lookup."""
    lookup: dict[tuple[str, str], float] = {}
    for r in records:
        key = (r["evaluator_id"], r["candidate_id"])
        lookup[key] = float(r["llm_score"])
    return lookup


# Receiver decision.

def candidate_decision(
    candidate_id: str,
    proposer_id: str,
    utility_provider: UtilityProvider,
    current_partner_id: str | None = None,
    reservation_utility: float = DEFAULT_RESERVATION_UTILITY,
    switching_cost: float = 0.0,
) -> int:
    """Return whether the receiver accepts under the baseline-improvement rule."""
    proposer_utility = utility_provider.get_utility(candidate_id, proposer_id)
    if current_partner_id is None:
        baseline = reservation_utility
    else:
        current_utility = utility_provider.get_utility(candidate_id, current_partner_id)
        baseline = max(reservation_utility, current_utility + switching_cost)
    return int(proposer_utility > baseline)


def _first_round_at(series: list[int], target: int) -> int | None:
    return next((index for index, value in enumerate(series, 1) if value >= target), None)


def _matching_quality(
    final_pairs: list[tuple[str, str, str]],
    males: list[Agent],
    females: list[Agent],
    provider: UtilityProvider,
) -> dict[str, Any]:
    """Compute quality metrics only from already cached values (never calls an LLM)."""
    male_ids = [agent.agent_id for agent in males]
    female_ids = [agent.agent_id for agent in females]
    male_ranks: list[int] = []
    female_ranks: list[int] = []
    mutual_scores: list[float] = []
    ranks_complete = True
    pair_map: dict[str, str] = {}
    for male_id, female_id, _ in final_pairs:
        pair_map[male_id] = female_id
        pair_map[female_id] = male_id
        male_score = provider.peek_utility(male_id, female_id)
        female_score = provider.peek_utility(female_id, male_id)
        if male_score is not None and female_score is not None:
            mutual_scores.append(50.0 * (male_score + female_score))
        male_pool = [provider.peek_utility(male_id, fid) for fid in female_ids]
        female_pool = [provider.peek_utility(female_id, mid) for mid in male_ids]
        if male_score is None or any(value is None for value in male_pool):
            ranks_complete = False
        else:
            male_ranks.append(1 + sum(value > male_score for value in male_pool))  # type: ignore[operator]
        if female_score is None or any(value is None for value in female_pool):
            ranks_complete = False
        else:
            female_ranks.append(1 + sum(value > female_score for value in female_pool))  # type: ignore[operator]
    blocking_pairs = 0
    blocking_complete = True
    agent_by_id = {agent.agent_id: agent for agent in [*males, *females]}
    for male_id in male_ids:
        for female_id in female_ids:
            if pair_map.get(male_id) == female_id:
                continue
            male_to_female = provider.peek_utility(male_id, female_id)
            female_to_male = provider.peek_utility(female_id, male_id)
            if male_to_female is None or female_to_male is None:
                blocking_complete = False
                continue
            male_current = pair_map.get(male_id)
            female_current = pair_map.get(female_id)
            male_baseline = agent_by_id[male_id].reservation_utility
            female_baseline = agent_by_id[female_id].reservation_utility
            if male_current is not None:
                current = provider.peek_utility(male_id, male_current)
                if current is None:
                    blocking_complete = False
                    continue
                male_baseline = max(male_baseline, current)
            if female_current is not None:
                current = provider.peek_utility(female_id, female_current)
                if current is None:
                    blocking_complete = False
                    continue
                female_baseline = max(female_baseline, current)
            if male_to_female > male_baseline and female_to_male > female_baseline:
                blocking_pairs += 1

    rank_gap = None
    if ranks_complete and male_ranks and female_ranks:
        male_mr = float(np.mean(male_ranks))
        female_mr = float(np.mean(female_ranks))
        rank_gap = round(abs(male_mr - female_mr), 4)

    return {
        "male_mean_rank": round(float(np.mean(male_ranks)), 4) if ranks_complete and male_ranks else None,
        "female_mean_rank": round(float(np.mean(female_ranks)), 4) if ranks_complete and female_ranks else None,
        "rank_gap": rank_gap,
        "mutual_mean_score": round(float(np.mean(mutual_scores)), 4) if mutual_scores else None,
        "mutual_median_score": round(float(np.median(mutual_scores)), 4) if mutual_scores else None,
        "rank_metrics_complete": ranks_complete,
        "blocking_pairs": blocking_pairs if blocking_complete else None,
        "blocking_pairs_complete": blocking_complete,
    }


def _score_based_tied_rank(
    evaluator_id: str,
    candidate_id: str,
    comparison_pool: list[str],
    provider: UtilityProvider,
) -> int | None:
    score = provider.peek_utility(evaluator_id, candidate_id)
    pool = [provider.peek_utility(evaluator_id, other_id) for other_id in comparison_pool]
    if score is None or any(value is None for value in pool):
        return None
    return 1 + sum(value > score for value in pool)  # type: ignore[operator]


def _agent_outcomes(
    agents: list[Agent],
    males: list[Agent],
    females: list[Agent],
    partner: dict[str, str | None],
    status: dict[str, str],
    provider: UtilityProvider,
    proposal_counts: dict[str, int],
    accepted_counts: dict[str, int],
    received_counts: dict[str, int],
    received_accepted_counts: dict[str, int],
) -> list[dict[str, Any]]:
    """Return final per-agent outcomes without triggering new utility queries."""
    male_ids = [agent.agent_id for agent in males]
    female_ids = [agent.agent_id for agent in females]
    outcomes: list[dict[str, Any]] = []
    for agent in agents:
        agent_id = agent.agent_id
        partner_id = partner[agent_id]
        pool_ids = female_ids if agent.gender == "male" else male_ids
        own_score = None
        partner_score = None
        mutual_score = None
        own_rank = None
        if partner_id is not None:
            own_utility = provider.peek_utility(agent_id, partner_id)
            partner_utility = provider.peek_utility(partner_id, agent_id)
            if own_utility is not None:
                own_score = round(100.0 * own_utility, 4)
                own_rank = _score_based_tied_rank(
                    agent_id, partner_id, pool_ids, provider
                )
            if partner_utility is not None:
                partner_score = round(100.0 * partner_utility, 4)
            if own_utility is not None and partner_utility is not None:
                mutual_score = round(50.0 * (own_utility + partner_utility), 4)

        proposals_made = proposal_counts.get(agent_id, 0)
        accepted_made = accepted_counts.get(agent_id, 0)
        proposals_received = received_counts.get(agent_id, 0)
        accepted_received = received_accepted_counts.get(agent_id, 0)
        outcomes.append({
            "agent_id": agent_id,
            "gender": agent.gender,
            "matched": partner_id is not None,
            "partner_id": partner_id,
            "match_status": status[agent_id],
            "own_score": own_score,
            "partner_score": partner_score,
            "mutual_score": mutual_score,
            "own_rank": own_rank,
            "proposals_made": proposals_made,
            "accepted_proposals_made": accepted_made,
            "proposal_acceptance_rate": (
                round(accepted_made / proposals_made, 6)
                if proposals_made else None
            ),
            "proposals_received": proposals_received,
            "accepted_proposals_received": accepted_received,
            "received_acceptance_rate": (
                round(accepted_received / proposals_received, 6)
                if proposals_received else None
            ),
            "feedback_samples": len(agent.history_y),
            "initial_theta": np.round(agent.initial_theta, 6).tolist(),
            "theta_prior": np.round(agent.theta_prior, 6).tolist(),
            "final_theta": np.round(agent.theta, 6).tolist(),
        })
    return outcomes


# -- Matching Loop -------------------------------------------------------------

def run_bandit_matching(
    agents: list[Agent],
    profiles: list[dict[str, Any]],
    score_lookup: dict[tuple[str, str], float] | None = None,
    utility_provider: UtilityProvider | None = None,
    total_rounds: int = DEFAULT_TOTAL_ROUNDS,
    seed: int = 42,
    epsilon_u: float = DEFAULT_EPSILON_U,
    reservation_utility: float = DEFAULT_RESERVATION_UTILITY,
    candidate_set_size: int = DEFAULT_CANDIDATE_SET_SIZE,
    proposal_cost: float = DEFAULT_PROPOSAL_COST,
    proposal_cost_increment: float = DEFAULT_PROPOSAL_COST_INCREMENT,
    switching_cost: float = DEFAULT_SWITCHING_COST,
    lock_prob: float = DEFAULT_LOCK_PROB,
    proposal_policy: str = DEFAULT_PROPOSAL_POLICY,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run decentralized matching with local bandit-guided proposals.

    Each round activates every non-permanently matched agent once in random
    order. During one activation, the agent observes a local candidate set and
    may try multiple candidates until one accepts, the candidate set is
    exhausted, or the proposal index becomes non-positive. The q-th proposal
    cost is ``c0 + c1 * (q - 1)``.

    Utility-threshold filtering
    ---------------------------
      - Compute baseline utility b_i,t:
        * single agent -> b = r_i
        * temporarily matched agent -> b = max(r_i, U_i(current partner))
      - For candidate j, compute incremental utility Delta U = U_i(j) - b_i,t.
      - Candidate j is eligible only when Delta U > epsilon_U.
      - If the eligible set is empty, the agent skips this activation.

    Parameters
    ----------
    agents : list[Agent]
        All agents with initialized bandit models.
    profiles : list[dict]
        Original profile dictionaries used for context extraction.
    score_lookup : dict, optional
        Legacy interface; wrapped as a strict ``CachedScoreProvider`` when provided.
    utility_provider : UtilityProvider, optional
        Source of directional utilities. Takes precedence over ``score_lookup``.
    total_rounds : int
        Number of matching rounds.
    seed : int
        Random seed.
    candidate_set_size : int
        Local candidate-set size per activation; non-positive means the full pool.
    proposal_cost : float
        Cost of the first proposal, c0.
    proposal_cost_increment : float
        Additional within-activation proposal cost increment, c1.
    switching_cost : float
        Extra utility improvement required for an engaged receiver to switch.
    lock_prob : float
        Probability that a temporary pair becomes permanent at the end of a round.
    verbose : bool
        Whether to print progress information.

    Returns
    -------
    dict
        Dictionary containing matching history, final matches, and summary statistics.
    """
    if candidate_set_size < 0:
        candidate_set_size = 0
    if proposal_cost < 0 or proposal_cost_increment < 0 or switching_cost < 0:
        raise ValueError("proposal costs and switching_cost must be non-negative")
    if not 0.0 <= lock_prob <= 1.0:
        raise ValueError("lock_prob must be in [0, 1]")
    if proposal_policy not in PROPOSAL_POLICIES:
        raise ValueError(
            f"proposal_policy must be one of {PROPOSAL_POLICIES}, got {proposal_policy!r}"
        )

    rng = np.random.default_rng(seed)
    if utility_provider is None:
        if score_lookup is None:
            raise ValueError("utility_provider or score_lookup is required")
        utility_provider = CachedScoreProvider(score_lookup)

    # Build indices.
    agent_map: dict[str, Agent] = {a.agent_id: a for a in agents}
    profile_map: dict[str, dict[str, Any]] = {p["agent_id"]: p for p in profiles}

    males = [a for a in agents if a.gender == "male"]
    females = [a for a in agents if a.gender == "female"]

    if verbose:
        print(f"Agents: {len(males)}M + {len(females)}F = {len(agents)} total")
        print(f"Rounds: {total_rounds}  |  seed: {seed}")
        print(f"Receiver rule: switching_cost={switching_cost}")
        print(f"epsilon_U={epsilon_u}, reservation_utility={reservation_utility}, "
              f"candidate_set_size={candidate_set_size}, proposal_cost={proposal_cost}+"
              f"{proposal_cost_increment}*(q-1), "
              f"lock_prob={lock_prob}, proposal_policy={proposal_policy}")
        if agents:
            print(f"Acceptance cold start: prior={agents[0].acceptance_prior}")
        print()

    # Matching state.
    # Temporary pairs after each round.
    # status: Single | Engaged | Matched
    status: dict[str, str] = {a.agent_id: "Single" for a in agents}
    partner: dict[str, str | None] = {a.agent_id: None for a in agents}

    # Tracking.
    round_proposals: list[int] = []
    round_accepts: list[int] = []
    round_matched: list[int] = []
    history_singles: list[int] = []
    round_epsilon_skipped: list[int] = []  # Activations skipped by epsilon_U filtering.
    round_activations: list[int] = []
    round_exposures: list[int] = []
    round_nonpositive_stops: list[int] = []
    proposal_counts: dict[str, int] = {a.agent_id: 0 for a in agents}
    accepted_counts: dict[str, int] = {a.agent_id: 0 for a in agents}
    received_counts: dict[str, int] = {a.agent_id: 0 for a in agents}
    received_accepted_counts: dict[str, int] = {a.agent_id: 0 for a in agents}

    global_x: dict[str, list[np.ndarray]] = {
        "male_proposer": [], "female_proposer": [],
        "male_receiver": [], "female_receiver": [],
    }
    global_y: dict[str, list[int]] = {key: [] for key in global_x}

    # Record permanently matched agents each round.
    round_permanent: list[int] = []

    for rnd in range(1, total_rounds + 1):
        # Each round activates every agent that has not permanently exited.
        active_order = [aid for aid, state in status.items() if state != "Matched"]
        rng.shuffle(active_order)

        n_proposals = 0
        n_accepts = 0
        n_epsilon_skipped = 0
        n_exposures = 0
        n_nonpositive_stops = 0

        for active_id in active_order:
            active = agent_map[active_id]
            if status[active_id] == "Matched":
                continue

            # Select the opposite-side candidate pool.
            candidates = females if active.gender == "male" else males
            available_ids = [c.agent_id for c in candidates
                             if status[c.agent_id] != "Matched"
                             and c.agent_id != partner[active_id]]
            if candidate_set_size > 0 and len(available_ids) > candidate_set_size:
                candidate_ids = rng.choice(
                    available_ids, size=candidate_set_size, replace=False
                ).tolist()
            else:
                candidate_ids = available_ids

            if not candidate_ids:
                continue
            n_exposures += len(candidate_ids)
            remaining = list(candidate_ids)
            q = 1
            made_eligible_proposal = False

            # Execute the full within-activation q-process.
            while remaining:
                ri = active.reservation_utility
                current_partner = partner[active_id]
                if current_partner is None:
                    b_it = ri
                else:
                    b_it = max(
                        ri,
                        utility_provider.get_utility(active_id, current_partner),
                    )

                current_cost = proposal_cost + proposal_cost_increment * (q - 1)
                feasible_candidates: list[tuple[str, float, float, np.ndarray]] = []
                for cid in remaining:
                    x = active.get_context_vector(profile_map[cid])
                    delta_u = utility_provider.get_utility(active_id, cid) - b_it
                    if delta_u > epsilon_u:
                        if proposal_policy == "bandit_ucb":
                            proposal_idx = (
                                delta_u * active.predict_ucb_probability(x) - current_cost
                            )
                        else:
                            proposal_idx = delta_u - current_cost
                        feasible_candidates.append((cid, proposal_idx, delta_u, x))

                if not feasible_candidates:
                    if not made_eligible_proposal:
                        n_epsilon_skipped += 1
                    break
                feasible_positive = [
                    item for item in feasible_candidates if item[1] > 0.0
                ]
                if not feasible_positive:
                    n_nonpositive_stops += 1
                    break
                if proposal_policy == "random_eligible":
                    best_index = int(rng.integers(len(feasible_positive)))
                    best_cid, best_idx, _best_delta_u, x = feasible_positive[best_index]
                else:
                    best_cid, best_idx, _best_delta_u, x = max(
                        feasible_positive, key=lambda item: item[1]
                    )
                if best_idx <= 0.0:
                    n_nonpositive_stops += 1
                    break

                made_eligible_proposal = True
                remaining.remove(best_cid)
                n_proposals += 1
                proposal_counts[active_id] += 1
                received_counts[best_cid] += 1
                y = candidate_decision(
                    candidate_id=best_cid,
                    proposer_id=active_id,
                    utility_provider=utility_provider,
                    current_partner_id=partner[best_cid],
                    reservation_utility=agent_map[best_cid].reservation_utility,
                    switching_cost=switching_cost,
                )

                active.history_x.append(x.copy())
                active.history_y.append(y)
                if proposal_policy == "bandit_ucb":
                    active.fit_local_model()
                proposer_key = f"{active.gender}_proposer"
                receiver_key = f"{agent_map[best_cid].gender}_receiver"
                global_x[proposer_key].append(x.copy())
                global_y[proposer_key].append(y)
                receiver_x = agent_map[best_cid].get_context_vector(profile_map[active_id])
                global_x[receiver_key].append(receiver_x.copy())
                global_y[receiver_key].append(y)

                if y == 0:
                    q += 1
                    continue

                n_accepts += 1
                accepted_counts[active_id] += 1
                received_accepted_counts[best_cid] += 1
                if partner[active_id] is not None:
                    old_pid = partner[active_id]
                    status[old_pid] = "Single"
                    partner[old_pid] = None
                if partner[best_cid] is not None:
                    old_pid = partner[best_cid]
                    status[old_pid] = "Single"
                    partner[old_pid] = None
                status[active_id] = "Engaged"
                status[best_cid] = "Engaged"
                partner[active_id] = best_cid
                partner[best_cid] = active_id
                break

        # Per-round statistics.
        seen_engaged: set[str] = set()
        for aid, state in list(status.items()):
            pid = partner[aid]
            if state != "Engaged" or pid is None or aid in seen_engaged:
                continue
            seen_engaged.update((aid, pid))
            if rng.random() < lock_prob:
                status[aid] = "Matched"
                status[pid] = "Matched"

        n_single = sum(1 for s in status.values() if s == "Single")
        n_engaged = sum(1 for s in status.values() if s == "Engaged")
        n_permanent = sum(1 for s in status.values() if s == "Matched")

        round_proposals.append(n_proposals)
        round_accepts.append(n_accepts)
        round_matched.append(n_engaged + n_permanent)
        round_permanent.append(n_permanent)
        history_singles.append(n_single)
        round_epsilon_skipped.append(n_epsilon_skipped)
        round_activations.append(len(active_order))
        round_exposures.append(n_exposures)
        round_nonpositive_stops.append(n_nonpositive_stops)

        if verbose and (rnd % 50 == 0 or rnd == 1):
            n_matched_agents = n_engaged + n_permanent
            total_hist = sum(len(a.history_y) for a in agents)
            print(
                f"  Round {rnd:4d}/{total_rounds}  |  "
                f"proposals: {n_proposals:3d}  accepts: {n_accepts:3d}  "
                f"matched: {n_matched_agents:3d} (permanent: {n_permanent:3d})  "
                f"singles: {n_single:3d}  "
                f"epsilon-skipped: {n_epsilon_skipped:3d}  fb: {total_hist}"
            )

    # Collect final results.
    final_pairs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for a in agents:
        p = partner[a.agent_id]
        if p is not None and a.agent_id not in seen and p not in seen:
            male_id, female_id = ((a.agent_id, p) if a.gender == "male"
                                  else (p, a.agent_id))
            pair_type = "permanent" if status[a.agent_id] == "Matched" else "temporary"
            final_pairs.append((male_id, female_id, pair_type))
            seen.add(a.agent_id)
            seen.add(p)

    n_final_matched = len(final_pairs) * 2
    n_final_single = len(agents) - n_final_matched
    n_permanent_matched = sum(s == "Matched" for s in status.values())
    n_temporary_matched = sum(s == "Engaged" for s in status.values())

    # Collect bandit learning statistics.
    total_feedback = sum(len(a.history_y) for a in agents)
    total_accepts = sum(sum(a.history_y) for a in agents)

    # Summaries by gender.
    m_thetas = np.array([a.theta for a in agents if a.gender == "male"])
    f_thetas = np.array([a.theta for a in agents if a.gender == "female"])
    dim = agents[0].dim if agents else 0
    lambda_reg = agents[0].lambda_reg if agents else 1.0
    acceptance_prior = agents[0].acceptance_prior if agents else 0.5

    global_learning: dict[str, Any] = {"feature_names": agents[0].feature_names if agents else []}
    for key in global_x:
        labels = global_y[key]
        theta = fit_pooled_logistic_model(
            global_x[key],
            labels,
            lambda_reg,
            dim,
            acceptance_prior=acceptance_prior,
        )
        positives = int(sum(labels))
        global_learning[key] = {
            "theta": np.round(theta, 6).tolist(),
            "samples": len(labels),
            "positive_samples": positives,
            "negative_samples": len(labels) - positives,
            "acceptance_rate": round(positives / len(labels), 6) if labels else None,
        }

    quality = _matching_quality(final_pairs, males, females, utility_provider)
    agent_outcomes = _agent_outcomes(
        agents,
        males,
        females,
        partner,
        status,
        utility_provider,
        proposal_counts,
        accepted_counts,
        received_counts,
        received_accepted_counts,
    )
    provider_stats = utility_provider.stats()

    return {
        "config": {
            "total_agents": len(agents),
            "n_male": len(males),
            "n_female": len(females),
            "total_rounds": total_rounds,
            "seed": seed,
            "epsilon_u": epsilon_u,
            "reservation_utility": reservation_utility,
            "candidate_set_size": candidate_set_size,
            "proposal_cost": proposal_cost,
            "proposal_cost_increment": proposal_cost_increment,
            "switching_cost": switching_cost,
            "lock_prob": lock_prob,
            "proposal_policy": proposal_policy,
            "lambda_reg": agents[0].lambda_reg if agents else None,
            "beta": agents[0].beta if agents else None,
            "acceptance_prior": agents[0].acceptance_prior if agents else None,
            "context_setting": agents[0].context_setting if agents else None,
            "feature_names": agents[0].feature_names if agents else [],
            "activation_process": "all-active-once-per-round; multi-proposal-q-process",
        },
        "results": {
            "matched_agents": n_final_matched,
            "final_matched_agents": n_final_matched,
            "final_single_agents": n_final_single,
            "permanent_matched_agents": n_permanent_matched,
            "temporary_matched_agents": n_temporary_matched,
            "final_matching_rate": round(n_final_matched / max(1, len(agents)), 6),
            "permanent_matching_rate": round(n_permanent_matched / max(1, len(agents)), 6),
            "quality_matching_scope": "final_pairs",
            "final_pairs": [
                {"male": m, "female": f, "match_type": match_type}
                for m, f, match_type in final_pairs
            ],
            "total_proposals": sum(round_proposals),
            "total_accepts": total_accepts,
            "total_feedback": total_feedback,
            "total_epsilon_skipped": sum(round_epsilon_skipped),
            "total_candidate_exposures": sum(round_exposures),
            "acceptance_rate": round(total_accepts / total_feedback, 6) if total_feedback else None,
            "first_full_match_round": _first_round_at(round_matched, len(agents)),
            "first_full_permanent_round": _first_round_at(round_permanent, len(agents)),
            **quality,
        },
        "agent_outcomes": agent_outcomes,
        "learning": {
            "male_theta_mean": np.round(m_thetas.mean(axis=0), 6).tolist(),
            "male_theta_std": np.round(m_thetas.std(axis=0), 6).tolist(),
            "female_theta_mean": np.round(f_thetas.mean(axis=0), 6).tolist(),
            "female_theta_std": np.round(f_thetas.std(axis=0), 6).tolist(),
            "mean_feedback_per_agent": round(total_feedback / max(1, len(agents)), 2),
            "feature_names": agents[0].feature_names if agents else [],
        },
        "global_learning": global_learning,
        "utility_queries": provider_stats,
        "history": {
            "proposals_per_round": round_proposals,
            "accepts_per_round": round_accepts,
            "matched_per_round": round_matched,
            "permanent_per_round": round_permanent,
            "singles_per_round": history_singles,
            "epsilon_skipped_per_round": round_epsilon_skipped,
            "activations_per_round": round_activations,
            "candidate_exposures_per_round": round_exposures,
            "nonpositive_index_stops_per_round": round_nonpositive_stops,
        },
    }


# CLI.

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Decentralized matching with local Logistic-UCB agents"
    )
    ap.add_argument(
        "--profiles", type=str, default=DEFAULT_PROFILES,
        help="Path to a public-profile JSON file",
    )
    ap.add_argument(
        "--scores", type=str, default=DEFAULT_SCORES,
        help="Path to the online score cache or user-provided cached scores",
    )
    ap.add_argument(
        "--utility-provider", choices=("cached", "online"), default="online",
        help="Utility source: strict cache or online LLM scoring on cache misses (default: online)",
    )
    ap.add_argument(
        "--prompts", type=str, default=str(DEFAULT_PROMPTS_PATH),
        help="Path to the prompts JSON used by online scoring",
    )
    ap.add_argument(
        "--model", type=str, default=None,
        help="Online scoring model name (defaults to OPENAI_MODEL or provider default)",
    )
    ap.add_argument(
        "--temperature", type=float, default=DEFAULT_LLM_TEMPERATURE,
        help="Online scoring temperature",
    )
    ap.add_argument(
        "--rounds", type=int, default=DEFAULT_TOTAL_ROUNDS,
        help="Number of matching rounds",
    )
    ap.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )
    ap.add_argument(
        "--lambda-reg", type=float, default=DEFAULT_LAMBDA_REG,
        help="L2 regularization parameter lambda_i",
    )
    ap.add_argument(
        "--beta", type=float, default=DEFAULT_BETA,
        help="UCB exploration coefficient",
    )
    ap.add_argument(
        "--acceptance-prior", type=float, default=DEFAULT_ACCEPTANCE_PRIOR,
        help="Cold-start base acceptance probability p0",
    )
    ap.add_argument(
        "--epsilon-u", type=float, default=DEFAULT_EPSILON_U,
        help="Incremental utility threshold; candidates are eligible only when Delta U > epsilon_U",
    )
    ap.add_argument(
        "--reservation-utility", type=float, default=DEFAULT_RESERVATION_UTILITY,
        help="Single-agent reservation utility r_i",
    )
    ap.add_argument(
        "--candidate-set-size", type=int, default=DEFAULT_CANDIDATE_SET_SIZE,
        help="Randomly exposed candidates per activation; <=0 means the full pool",
    )
    ap.add_argument(
        "--proposal-cost", type=float, default=DEFAULT_PROPOSAL_COST,
        help="First proposal cost c0",
    )
    ap.add_argument(
        "--proposal-cost-increment", type=float, default=DEFAULT_PROPOSAL_COST_INCREMENT,
        help="Within-activation proposal cost increment c1",
    )
    ap.add_argument(
        "--switching-cost", type=float, default=DEFAULT_SWITCHING_COST,
        help="Extra utility required for a receiver to switch partners",
    )
    ap.add_argument(
        "--lock-prob", type=float, default=DEFAULT_LOCK_PROB,
        help="Probability that a temporary pair becomes permanent each round",
    )
    ap.add_argument(
        "--proposal-policy", choices=PROPOSAL_POLICIES, default=DEFAULT_PROPOSAL_POLICY,
        help="Proposal policy: bandit_ucb, utility_only, or random_eligible",
    )
    ap.add_argument(
        "--context-setting", choices=tuple(CONTEXT_FEATURES),
        default=DEFAULT_CONTEXT_SETTING,
        help="Context feature setting",
    )
    ap.add_argument(
        "--output", type=str, default=None,
        help="Output JSON path (default: outputs/)",
    )

    args = ap.parse_args()

    # Validate required files.
    required_paths = [(args.profiles, "profiles")]
    if args.utility_provider == "cached":
        required_paths.append((args.scores, "scores"))
    else:
        required_paths.append((args.prompts, "prompts"))
    for path, name in required_paths:
        if not Path(path).exists():
            print(f"Error: missing {name} file: {path}", file=sys.stderr)
            sys.exit(1)

    # Load inputs.
    print(f"Loading profiles: {args.profiles}")
    profiles = load_profiles(args.profiles)
    print(f"  {len(profiles)} agents")

    if Path(args.scores).exists():
        print(f"Loading utility cache: {args.scores}")
        records = load_scores(args.scores)
        print(f"  {len(records)} pairs")
    else:
        records = []

    if args.utility_provider == "cached":
        provider: UtilityProvider = CachedScoreProvider(records)
    else:
        provider = OnlineLLMScoreProvider(
            profiles,
            args.scores,
            prompts_path=args.prompts,
            model=args.model,
            temperature=args.temperature,
        )

    # Build agents.
    print(f"\nInitializing agents (lambda={args.lambda_reg}, beta={args.beta}, "
          f"epsilon_U={args.epsilon_u}, r_i={args.reservation_utility}, "
          f"p0={args.acceptance_prior}) ...")
    agents = Agent.load_all(
        args.profiles,
        lambda_reg=args.lambda_reg,
        beta=args.beta,
        reservation_utility=args.reservation_utility,
        epsilon_u=args.epsilon_u,
        context_setting=args.context_setting,
        acceptance_prior=args.acceptance_prior,
    )
    print(f"  {len(agents)} agents ready")

    # Run matching.
    t0 = time.time()
    result = run_bandit_matching(
        agents=agents,
        profiles=profiles,
        utility_provider=provider,
        total_rounds=args.rounds,
        seed=args.seed,
        epsilon_u=args.epsilon_u,
        reservation_utility=args.reservation_utility,
        candidate_set_size=args.candidate_set_size,
        proposal_cost=args.proposal_cost,
        proposal_cost_increment=args.proposal_cost_increment,
        switching_cost=args.switching_cost,
        lock_prob=args.lock_prob,
        proposal_policy=args.proposal_policy,
        verbose=True,
    )
    elapsed = time.time() - t0

    # Summarize.
    r = result["results"]
    l = result["learning"]
    print(f"\n{'=' * 55}")
    print(f"Done in {elapsed:.1f}s")
    print(f"  Final matched: {r['final_matched_agents']}/{result['config']['total_agents']} agents")
    print(f"  Permanent matched: {r['permanent_matched_agents']}/{result['config']['total_agents']} agents")
    print(f"  Quality matching scope: {r['quality_matching_scope']}")
    print(f"  Total proposals: {r['total_proposals']}  |  Total accepts: {r['total_accepts']}")
    print(f"  Total feedback samples: {r['total_feedback']}")
    print(f"  Epsilon-filtered activations: {r['total_epsilon_skipped']}")
    print(f"  Mean feedback per agent: {l['mean_feedback_per_agent']}")
    print(f"\n  Male theta mean: {l['male_theta_mean']}")
    print(f"  Female theta mean: {l['female_theta_mean']}")

    # Save output.
    if args.output:
        out_path = Path(args.output)
    else:
        scores_name = Path(args.scores).stem
        out_dir = Path(DEFAULT_OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        cold_start_suffix = ""
        if args.acceptance_prior != 0.5:
            cold_start_suffix = f"_ap{args.acceptance_prior}"
        out_path = out_dir / (
            f"bandit_{args.proposal_policy}_{args.context_setting}_"
            f"l{args.lambda_reg}_b{args.beta}{cold_start_suffix}_"
            f"e{args.epsilon_u}_r{args.reservation_utility}_lock{args.lock_prob}_"
            f"rounds{args.rounds}_c{args.candidate_set_size}_c0{args.proposal_cost}_"
            f"c1{args.proposal_cost_increment}_{scores_name}_seed{args.seed}.json"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nSaved result -> {out_path}")


if __name__ == "__main__":
    main()
