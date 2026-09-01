"""Directional utility providers used by the matching algorithms.

Utilities returned by this module are always normalised to ``[0, 1]``.  A
missing cached dyad is an error: silently inventing a neutral score changes the
experiment and makes incomplete score files very difficult to detect.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from .defaults import DEFAULT_LLM_TEMPERATURE, DEFAULT_PROMPTS_PATH


class UtilityProvider(ABC):
    """Interface for directional utility ``U_evaluator(candidate)``."""

    cache_hits: int = 0
    cache_misses: int = 0
    llm_calls: int = 0
    _queried_keys: set[tuple[str, str]]
    _total_possible_queries: int | None = None

    @abstractmethod
    def get_utility(self, evaluator_id: str, candidate_id: str) -> float:
        """Return a directional utility in ``[0, 1]``."""

    def _mark_query(self, evaluator_id: str, candidate_id: str) -> tuple[str, str]:
        key = (str(evaluator_id), str(candidate_id))
        self._queried_keys.add(key)
        return key

    def stats(self) -> dict[str, int | float | str | None]:
        unique_queries = len(getattr(self, "_queried_keys", set()))
        total_possible = getattr(self, "_total_possible_queries", None)
        return {
            "provider": type(self).__name__,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "llm_calls": self.llm_calls,
            "unique_utility_queries": unique_queries,
            "total_possible_queries": total_possible,
            "unique_query_fraction": (
                round(unique_queries / total_possible, 6)
                if total_possible else None
            ),
        }

    def peek_utility(self, evaluator_id: str, candidate_id: str) -> float | None:
        """Return an already cached utility without triggering scoring or counters."""
        return None


class CachedScoreProvider(UtilityProvider):
    """Read utilities from pre-computed dyadic score records."""

    def __init__(self, records: list[dict[str, Any]] | dict[tuple[str, str], float]):
        if isinstance(records, dict):
            self._scores = {key: float(value) for key, value in records.items()}
        else:
            self._scores = {
                (str(record["evaluator_id"]), str(record["candidate_id"])):
                    float(record["llm_score"])
                for record in records
            }
        self.cache_hits = 0
        self.cache_misses = 0
        self.llm_calls = 0
        self._queried_keys = set()
        self._total_possible_queries = len(self._scores)

    def get_utility(self, evaluator_id: str, candidate_id: str) -> float:
        key = self._mark_query(evaluator_id, candidate_id)
        try:
            score = self._scores[key]
        except KeyError as exc:
            self.cache_misses += 1
            raise KeyError(
                f"Missing dyadic utility {key[0]} -> {key[1]}; "
                "use OnlineLLMScoreProvider or provide a complete cache"
            ) from exc
        self.cache_hits += 1
        return max(0.0, min(1.0, score / 100.0))

    def peek_utility(self, evaluator_id: str, candidate_id: str) -> float | None:
        score = self._scores.get((str(evaluator_id), str(candidate_id)))
        return None if score is None else max(0.0, min(1.0, score / 100.0))


PairScorer = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


class OnlineLLMScoreProvider(UtilityProvider):
    """Cache-first provider that scores cache misses with the existing pipeline.

    ``pair_scorer`` is injectable so tests and alternative backends do not need
    network access.  When omitted, the provider lazily constructs the same
    DeepSeek backend and pairwise scoring flow used by ``scoring_pipeline.py``.
    """

    def __init__(
        self,
        profiles: list[dict[str, Any]],
        cache_path: str | Path,
        *,
        prompts_path: str | Path = DEFAULT_PROMPTS_PATH,
        pair_scorer: PairScorer | None = None,
        model: str | None = None,
        temperature: float = DEFAULT_LLM_TEMPERATURE,
    ):
        self._profiles = {str(p["agent_id"]): p for p in profiles}
        self.cache_path = Path(cache_path)
        self.prompts_path = str(prompts_path)
        self.model = model
        self.temperature = temperature
        self._pair_scorer = pair_scorer
        self._records: dict[tuple[str, str], dict[str, Any]] = {}
        self._backend: Any = None
        self._theories: dict[str, str] | None = None
        self.cache_hits = 0
        self.cache_misses = 0
        self.llm_calls = 0
        self._queried_keys = set()
        genders = [str(profile.get("gender")) for profile in profiles]
        n_male = sum(gender == "male" for gender in genders)
        n_female = sum(gender == "female" for gender in genders)
        self._total_possible_queries = 2 * n_male * n_female
        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as fh:
                records = json.load(fh)
            if not isinstance(records, list):
                raise TypeError(f"Utility cache must be a JSON array: {self.cache_path}")
            for record in records:
                key = (str(record["evaluator_id"]), str(record["candidate_id"]))
                self._records[key] = record

    def _default_score_pair(
        self, evaluator: dict[str, Any], candidate: dict[str, Any]
    ) -> dict[str, Any]:
        # Import lazily: cached experiments do not require the OpenAI SDK or key.
        try:
            from scoring_pipeline import (  # type: ignore[import-not-found]
                DeepSeekBackend,
                _score_one_pair,
                load_prompts,
            )
        except ImportError:
            from China_Market_Simulation.scoring_pipeline import (  # type: ignore[import-not-found]
                DeepSeekBackend,
                _score_one_pair,
                load_prompts,
            )

        if self._theories is None:
            self._theories = load_prompts(self.prompts_path)
        if self._backend is None:
            self._backend = DeepSeekBackend(
                model=self.model, temperature=self.temperature
            )
        record = _score_one_pair(
            self._backend,
            evaluator,
            candidate,
            self._theories[str(evaluator["gender"])],
        )
        if record is None:
            raise RuntimeError(
                f"Online LLM scoring failed for {evaluator['agent_id']} -> "
                f"{candidate['agent_id']}"
            )
        return record

    def _persist(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        records = [self._records[key] for key in sorted(self._records)]
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.cache_path)

    def get_utility(self, evaluator_id: str, candidate_id: str) -> float:
        key = self._mark_query(evaluator_id, candidate_id)
        cached = self._records.get(key)
        if cached is not None:
            self.cache_hits += 1
            return max(0.0, min(1.0, float(cached["llm_score"]) / 100.0))

        self.cache_misses += 1
        try:
            evaluator = self._profiles[key[0]]
            candidate = self._profiles[key[1]]
        except KeyError as exc:
            raise KeyError(f"Unknown profile in dyad {key[0]} -> {key[1]}") from exc
        if evaluator.get("gender") == candidate.get("gender"):
            raise ValueError(f"Cannot score same-gender dyad {key[0]} -> {key[1]}")

        scorer = self._pair_scorer or self._default_score_pair
        record = scorer(evaluator, candidate)
        record = dict(record)
        record["evaluator_id"] = key[0]
        record["candidate_id"] = key[1]
        score = float(record["llm_score"])
        record["llm_score"] = max(0.0, min(100.0, score))
        self._records[key] = record
        self.llm_calls += 1
        self._persist()
        return record["llm_score"] / 100.0

    def peek_utility(self, evaluator_id: str, candidate_id: str) -> float | None:
        record = self._records.get((str(evaluator_id), str(candidate_id)))
        if record is None:
            return None
        return max(0.0, min(1.0, float(record["llm_score"]) / 100.0))
