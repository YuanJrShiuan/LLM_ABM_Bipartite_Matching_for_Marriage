from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from China_Market_Simulation.bandit.agent import CONTEXT_FEATURES, Agent, build_context
from China_Market_Simulation.bandit.bandit_matching import run_bandit_matching
from China_Market_Simulation.bandit.defaults import (
    DEFAULT_ACCEPTANCE_PRIOR,
    DEFAULT_BETA,
    DEFAULT_CANDIDATE_SET_SIZE,
    DEFAULT_CONTEXT_SETTING,
    DEFAULT_EPSILON_U,
    DEFAULT_LAMBDA_REG,
    DEFAULT_LOCK_PROB,
    DEFAULT_PROPOSAL_POLICY,
    DEFAULT_RESERVATION_UTILITY,
    DEFAULT_TOTAL_ROUNDS,
)
from China_Market_Simulation.bandit.utility_provider import CachedScoreProvider, OnlineLLMScoreProvider
from China_Market_Simulation.axtell_matching import axtell_kimbrough
from China_Market_Simulation.gs_matching import (
    compute_score_tied_stats,
    count_score_blocking_pairs,
    verify_stability,
)
from China_Market_Simulation.scoring_pipeline import DIMENSIONS, validate_and_normalise


def profile(agent_id: str, gender: str, *, age: int = 30, income: int = 2500) -> dict:
    return {
        "agent_id": agent_id,
        "gender": gender,
        "age": age,
        "income_ratio": 1.0,
        "actual_monthly_income": income,
        "family_background": "urban",
        "housing": "owns_house",
        "education_level": "university_and_above",
        "appearance": "average",
        "short_description": agent_id,
    }


class DefaultConfigTests(unittest.TestCase):
    def test_public_defaults_match_main_paper_configuration(self) -> None:
        self.assertEqual(DEFAULT_CONTEXT_SETTING, "dyadic_compact")
        self.assertEqual(DEFAULT_PROPOSAL_POLICY, "bandit_ucb")
        self.assertEqual(DEFAULT_TOTAL_ROUNDS, 500)
        self.assertEqual(DEFAULT_CANDIDATE_SET_SIZE, 25)
        self.assertEqual(DEFAULT_RESERVATION_UTILITY, 0.25)
        self.assertEqual(DEFAULT_LOCK_PROB, 0.05)
        self.assertEqual(DEFAULT_EPSILON_U, 0.01)
        self.assertEqual(DEFAULT_BETA, 1.0)
        self.assertEqual(DEFAULT_LAMBDA_REG, 1.0)
        self.assertEqual(DEFAULT_ACCEPTANCE_PRIOR, 0.5)


class ScoringPipelineTests(unittest.TestCase):
    def test_validate_accepts_overall_desirability_as_llm_score(self) -> None:
        parsed = {
            "evaluator_id": "M1",
            "candidate_id": "F1",
            "dimension_scores": {name: 50 for name in DIMENSIONS},
            "overall_desirability": 77,
            "brief_reason": "schema compatibility",
        }
        record = validate_and_normalise(parsed, "M1", "F1")
        self.assertEqual(record["evaluator_id"], "M1")
        self.assertEqual(record["candidate_id"], "F1")
        self.assertEqual(record["llm_score"], 77.0)
        self.assertEqual(record["overall_desirability"], 77)


class UtilityProviderTests(unittest.TestCase):
    def test_cached_provider_never_silently_invents_50(self) -> None:
        provider = CachedScoreProvider({("M1", "F1"): 75.0})
        self.assertEqual(provider.get_utility("M1", "F1"), 0.75)
        with self.assertRaisesRegex(KeyError, "Missing dyadic utility"):
            provider.get_utility("F1", "M1")
        stats = provider.stats()
        self.assertEqual(stats["unique_utility_queries"], 2)
        self.assertEqual(stats["total_possible_queries"], 1)

    def test_online_provider_scores_once_and_persists_cache(self) -> None:
        profiles = [profile("M1", "male"), profile("F1", "female")]
        calls: list[tuple[str, str]] = []

        def scorer(evaluator: dict, candidate: dict) -> dict:
            calls.append((evaluator["agent_id"], candidate["agent_id"]))
            return {"llm_score": 82.0, "brief_reason": "test"}

        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "cache.json"
            provider = OnlineLLMScoreProvider(
                profiles, cache_path, pair_scorer=scorer
            )
            self.assertEqual(provider.get_utility("M1", "F1"), 0.82)
            self.assertEqual(provider.get_utility("M1", "F1"), 0.82)
            self.assertEqual(calls, [("M1", "F1")])
            records = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(len(records), 1)
            self.assertEqual(provider.stats()["llm_calls"], 1)
            self.assertEqual(provider.stats()["unique_utility_queries"], 1)


class ContextTests(unittest.TestCase):
    def test_all_documented_context_settings_have_expected_dimension(self) -> None:
        proposer = profile("M1", "male", age=35, income=4000)
        candidate = profile("F1", "female", age=25, income=2000)
        for setting, names in CONTEXT_FEATURES.items():
            with self.subTest(setting=setting):
                x = build_context(proposer, candidate, setting)
                self.assertEqual(x.shape, (len(names),))
                self.assertTrue(np.isfinite(x).all())
        compact = build_context(proposer, candidate, "dyadic_compact")
        self.assertGreater(compact[0], 0.0)
        self.assertEqual(len(compact), 6)


class AcceptanceColdStartTests(unittest.TestCase):
    def test_default_acceptance_prior_preserves_empty_history_behavior(self) -> None:
        agent = Agent.from_profile(profile("M1", "male"), beta=0.0)
        x = np.zeros(agent.dim)
        self.assertAlmostEqual(agent.predict_probability(x), 0.5)
        self.assertAlmostEqual(agent.predict_ucb_probability(x), 0.5)

    def test_acceptance_prior_sets_empty_history_base_rate(self) -> None:
        agent = Agent.from_profile(profile("M1", "male"), beta=0.0, acceptance_prior=0.03)
        x = np.zeros(agent.dim)
        self.assertAlmostEqual(agent.predict_probability(x), 0.03)
        self.assertAlmostEqual(agent.predict_ucb_probability(x), 0.03)

    def test_theta_prior_sets_initial_theta_and_empty_fit_keeps_it(self) -> None:
        prior = np.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.1])
        agent = Agent.from_profile(
            profile("M1", "male"), beta=0.0, theta_prior=prior
        )
        self.assertTrue(np.allclose(agent.theta, prior))
        x = np.ones(agent.dim)
        expected = 1.0 / (1.0 + np.exp(-float(np.dot(prior, x))))
        self.assertAlmostEqual(agent.predict_probability(x), expected)

        agent.fit_local_model()
        self.assertTrue(np.allclose(agent.theta, prior))

    def test_initial_theta_sets_entry_belief_without_changing_theta_prior(self) -> None:
        initial = np.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.1])
        agent = Agent.from_profile(
            profile("M1", "male"), beta=0.0, initial_theta=initial
        )
        self.assertTrue(np.allclose(agent.theta, initial))
        self.assertTrue(np.allclose(agent.initial_theta, initial))
        self.assertTrue(np.allclose(agent.theta_prior, np.zeros(agent.dim)))

        replacement = -initial
        agent.set_initial_theta(replacement)
        self.assertTrue(np.allclose(agent.theta, replacement))
        self.assertTrue(np.allclose(agent.initial_theta, replacement))
        self.assertTrue(np.allclose(agent.theta_prior, np.zeros(agent.dim)))

    def test_initial_theta_dimension_must_match_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "initial_theta must have shape"):
            Agent.from_profile(profile("M1", "male"), initial_theta=[0.1, 0.2])

    def test_theta_prior_dimension_must_match_context(self) -> None:
        with self.assertRaisesRegex(ValueError, "theta_prior must have shape"):
            Agent.from_profile(profile("M1", "male"), theta_prior=[0.1, 0.2])

    def test_local_model_regularizes_toward_theta_prior(self) -> None:
        prior = np.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.1])
        agent = Agent.from_profile(
            profile("M1", "male"), beta=0.0, theta_prior=prior
        )
        agent.history_x.extend([np.zeros(agent.dim), np.zeros(agent.dim)])
        agent.history_y.extend([0, 1])
        agent.fit_local_model()
        self.assertTrue(np.allclose(agent.theta, prior, atol=1e-6))

class ActivationProcessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = [
            profile("M1", "male"),
            profile("M2", "male", age=31),
            profile("F1", "female"),
            profile("F2", "female", age=29),
        ]
        # Men consider both women, while both receivers reject them.  This makes
        # each male activation exhaust two candidates when later costs stay zero.
        self.scores = {}
        for male in ("M1", "M2"):
            for female in ("F1", "F2"):
                self.scores[(male, female)] = 90.0
                self.scores[(female, male)] = 0.0

    def agents(self) -> list[Agent]:
        return [
            Agent.from_profile(p, beta=0.0, reservation_utility=0.1)
            for p in self.profiles
        ]

    def test_every_active_agent_is_covered_and_rejections_continue_q_process(self) -> None:
        agents = self.agents()
        result = run_bandit_matching(
            agents,
            self.profiles,
            utility_provider=CachedScoreProvider(self.scores),
            total_rounds=2,
            candidate_set_size=2,
            lock_prob=0.0,
            verbose=False,
        )
        self.assertEqual(result["history"]["activations_per_round"], [4, 4])
        self.assertEqual([len(agents[0].history_y), len(agents[1].history_y)], [4, 4])
        self.assertEqual(result["results"]["matched_agents"], result["results"]["final_matched_agents"])
        self.assertEqual(result["results"]["quality_matching_scope"], "final_pairs")
        self.assertEqual(result["results"]["final_matching_rate"], 0.0)
        self.assertEqual(result["results"]["permanent_matching_rate"], 0.0)
        self.assertEqual(result["results"]["total_proposals"], 8)
        self.assertEqual(result["config"]["activation_process"],
                         "all-active-once-per-round; multi-proposal-q-process")
        outcomes = {
            row["agent_id"]: row
            for row in result["agent_outcomes"]
        }
        self.assertEqual(outcomes["M1"]["proposals_made"], 4)
        self.assertEqual(outcomes["M1"]["accepted_proposals_made"], 0)
        self.assertEqual(outcomes["M1"]["proposal_acceptance_rate"], 0.0)
        self.assertFalse(outcomes["M1"]["matched"])
        self.assertEqual(len(outcomes["M1"]["final_theta"]), agents[0].dim)

    def test_increasing_q_cost_stops_before_second_proposal(self) -> None:
        result = run_bandit_matching(
            self.agents(),
            self.profiles,
            utility_provider=CachedScoreProvider(self.scores),
            total_rounds=1,
            candidate_set_size=2,
            proposal_cost=0.0,
            proposal_cost_increment=0.5,
            lock_prob=0.0,
            verbose=False,
        )
        self.assertEqual(result["results"]["total_proposals"], 2)
        self.assertEqual(result["history"]["nonpositive_index_stops_per_round"], [2])
        self.assertIn("male_proposer", result["global_learning"])
        self.assertEqual(result["global_learning"]["male_proposer"]["samples"], 2)

    def test_utility_only_never_calls_bandit_prediction(self) -> None:
        agents = self.agents()

        def fail_prediction(_x):
            raise AssertionError("utility_only should not call predict_ucb_probability")

        for agent in agents:
            agent.predict_ucb_probability = fail_prediction  # type: ignore[method-assign]

        result = run_bandit_matching(
            agents,
            self.profiles,
            utility_provider=CachedScoreProvider(self.scores),
            total_rounds=1,
            candidate_set_size=2,
            proposal_policy="utility_only",
            lock_prob=0.0,
            verbose=False,
        )
        self.assertEqual(result["config"]["proposal_policy"], "utility_only")
        self.assertEqual(result["results"]["total_proposals"], 4)

    def test_random_eligible_samples_only_eligible_candidates(self) -> None:
        profiles = [
            profile("M1", "male"),
            profile("F1", "female"),
            profile("F2", "female"),
        ]
        scores = {
            ("M1", "F1"): 90.0,
            ("M1", "F2"): 5.0,
            ("F1", "M1"): 90.0,
            ("F2", "M1"): 0.0,
        }
        result = run_bandit_matching(
            [Agent.from_profile(p, reservation_utility=0.1) for p in profiles],
            profiles,
            utility_provider=CachedScoreProvider(scores),
            total_rounds=1,
            candidate_set_size=0,
            proposal_policy="random_eligible",
            lock_prob=0.0,
            verbose=False,
        )
        self.assertEqual(result["config"]["proposal_policy"], "random_eligible")
        self.assertEqual(result["results"]["final_pairs"][0]["female"], "F1")

    def test_bandit_ucb_policy_is_default_behavior(self) -> None:
        implicit = run_bandit_matching(
            self.agents(),
            self.profiles,
            utility_provider=CachedScoreProvider(self.scores),
            total_rounds=2,
            candidate_set_size=2,
            lock_prob=0.0,
            seed=7,
            verbose=False,
        )
        explicit = run_bandit_matching(
            self.agents(),
            self.profiles,
            utility_provider=CachedScoreProvider(self.scores),
            total_rounds=2,
            candidate_set_size=2,
            proposal_policy="bandit_ucb",
            lock_prob=0.0,
            seed=7,
            verbose=False,
        )
        self.assertEqual(implicit["results"], explicit["results"])
        self.assertEqual(explicit["config"]["proposal_policy"], "bandit_ucb")

class BaselineMetricTests(unittest.TestCase):
    def test_score_tied_rank_shares_best_rank_within_ties(self) -> None:
        records = [
            {"evaluator_id": "M1", "candidate_id": "F1", "llm_score": 90.0},
            {"evaluator_id": "M1", "candidate_id": "F2", "llm_score": 90.0},
            {"evaluator_id": "M1", "candidate_id": "F3", "llm_score": 80.0},
            {"evaluator_id": "F2", "candidate_id": "M1", "llm_score": 70.0},
            {"evaluator_id": "F2", "candidate_id": "M2", "llm_score": 70.0},
            {"evaluator_id": "F2", "candidate_id": "M3", "llm_score": 60.0},
        ]
        stats = compute_score_tied_stats({"M1": "F2"}, records)
        self.assertEqual(stats["men_mean_rank"], 1.0)
        self.assertEqual(stats["women_mean_rank"], 1.0)
        self.assertEqual(stats["rank_metric"], "score_based_tied_rank")

    def test_score_blocking_pairs_ignore_tie_order(self) -> None:
        records = [
            {"evaluator_id": "M1", "candidate_id": "F1", "llm_score": 80.0},
            {"evaluator_id": "M1", "candidate_id": "F2", "llm_score": 80.0},
            {"evaluator_id": "M2", "candidate_id": "F1", "llm_score": 80.0},
            {"evaluator_id": "M2", "candidate_id": "F2", "llm_score": 70.0},
            {"evaluator_id": "F1", "candidate_id": "M1", "llm_score": 80.0},
            {"evaluator_id": "F1", "candidate_id": "M2", "llm_score": 80.0},
            {"evaluator_id": "F2", "candidate_id": "M1", "llm_score": 80.0},
            {"evaluator_id": "F2", "candidate_id": "M2", "llm_score": 70.0},
        ]
        self.assertEqual(count_score_blocking_pairs({"M1": "F1", "M2": "F2"}, records), 0)

    def test_blocking_pair_counter_counts_all_pairs(self) -> None:
        matching = {"M1": "F2", "M2": "F1"}
        men_prefs = {"M1": ["F1", "F2"], "M2": ["F2", "F1"]}
        women_prefs = {"F1": ["M1", "M2"], "F2": ["M2", "M1"]}
        self.assertEqual(
            sorted(verify_stability(matching, men_prefs, women_prefs)),
            [("M1", "F1"), ("M2", "F2")],
        )

    def test_axtell_matched_agents_includes_temporary_pairs(self) -> None:
        men = ["M_1", "M_2"]
        women = ["F_1", "F_2"]
        men_prefs = {"M_1": women, "M_2": list(reversed(women))}
        women_prefs = {"F_1": men, "F_2": list(reversed(men))}
        result = axtell_kimbrough(
            men, women, men_prefs, women_prefs,
            total_periods=1, lock_prob=0.0, rng=random.Random(42),
        )
        self.assertEqual(result["n_permanent_matched_agents"], 0)
        self.assertEqual(
            result["n_matched_agents"], 4 - result["n_single_agents"]
        )
        self.assertEqual(result["n_matched_agents"], 2 * result["n_temp_pairs"])

if __name__ == "__main__":
    unittest.main()
