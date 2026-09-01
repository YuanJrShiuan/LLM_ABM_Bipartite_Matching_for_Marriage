"""
LLM Dyadic Scoring Pipeline - Phase 1 Core
==========================================
Pairwise LLM scoring using gender-specific CoT preference theories.

Each evaluator scores every opposite-gender candidate. The LLM receives:
  System: private_preference_theory (5-step CoT + few-shot examples)
  User:   evaluator's own public profile + candidate's public profile

Output: structured JSON -> validated -> persisted as outputs/dyadic_scores.json
         with ``llm_score`` as the primary ranking field for downstream use.

Execution is **sequential** (one request at a time) to respect API rate limits.

Usage
-----
.. code-block:: bash

    cd China_Market_Simulation

    # Default: randomly sample up to 10 M + 10 F from the chosen profile file
    python scoring_pipeline.py --seed 42

    # Different sample size:
    python scoring_pipeline.py --limit 3 --seed 42

    # Full chosen profile file:
    python scoring_pipeline.py --limit 0

    # Dry-run to inspect prompt assembly:
    python scoring_pipeline.py --dry-run

Environment
-----------
:OPENAI_API_KEY:  API key (required)
:OPENAI_BASE_URL: defaults to ``https://api.deepseek.com/v1``
:OPENAI_MODEL:    defaults to ``deepseek-v4-pro``
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

try:
    from bandit.defaults import (
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_MODEL,
        DEFAULT_LLM_TEMPERATURE,
        DEFAULT_OUTPUT_DIR,
        DEFAULT_PROFILES_PATH,
        DEFAULT_PROMPTS_PATH,
    )
except ImportError:  # imported as China_Market_Simulation.scoring_pipeline
    from .bandit.defaults import (
        DEFAULT_LLM_BASE_URL,
        DEFAULT_LLM_MODEL,
        DEFAULT_LLM_TEMPERATURE,
        DEFAULT_OUTPUT_DIR,
        DEFAULT_PROFILES_PATH,
        DEFAULT_PROMPTS_PATH,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env")

# -- Constants ----------------------------------------------------------------

PROMPTS_PATH = str(DEFAULT_PROMPTS_PATH)
PROFILES_PATH = str(DEFAULT_PROFILES_PATH)
OUTPUT_PATH = str(DEFAULT_OUTPUT_DIR / "dyadic_scores.json")

DIMENSIONS: list[str] = [
    "age_fit",
    "income_fit",
    "family_background_fit",
    "housing_fit",
    "education_fit",
    "appearance_fit",
]

REQUIRED_TOP_KEYS: list[str] = [
    "evaluator_id",
    "candidate_id",
    "dimension_scores",
    "llm_score",
    "brief_reason",
]


# -- Data Loading -------------------------------------------------------------

def load_prompts(path: str = PROMPTS_PATH) -> dict[str, str]:
    """Return ``{gender: private_preference_theory}`` from *prompts.json*."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    theories: dict[str, str] = {}
    for entry in data["mating_preferences"]:
        gender = entry["gender"]
        theories[gender] = entry["private_preference_theory"]

    missing = {"male", "female"} - set(theories)
    if missing:
        raise ValueError(
            f"prompts.json missing theories for: {missing}. "
            f"Found: {list(theories)}"
        )
    return theories


def load_profiles(path: str = PROFILES_PATH) -> list[dict[str, Any]]:
    """Load the public-profile array from JSON."""
    with open(path, "r", encoding="utf-8") as fh:
        profiles = json.load(fh)
    if not isinstance(profiles, list):
        raise TypeError(f"Expected a JSON array in {path}, got {type(profiles).__name__}")
    return profiles


# -- Prompt Assembly ----------------------------------------------------------

def _format_profile(p: dict[str, Any]) -> str:
    """Render one public profile as a compact text block for the LLM."""
    return (
        f"Agent ID: {p['agent_id']}\n"
        f"Gender: {p['gender']}\n"
        f"Age: {p['age']}\n"
        f"Actual Monthly Income: {p['actual_monthly_income']} RMB\n"
        f"Family Background: {p['family_background']}\n"
        f"Housing: {p['housing']}\n"
        f"Education Level: {p['education_level']}\n"
        f"Appearance: {p['appearance']}\n"
        f"Short Description: {p['short_description']}"
    )


def build_scoring_messages(
    evaluator: dict[str, Any],
    candidate: dict[str, Any],
    theory: str,
) -> tuple[str, str]:
    """Build ``(system_message, user_message)`` for one dyadic scoring call.

    *System* carries the full private-preference theory (CoT protocol,
    output schema, few-shot examples).  *User* carries both profiles so the
    LLM can run Step-0 self-calibration against the candidate.
    """
    system_message = theory

    user_message = (
        f"=== YOUR OWN PUBLIC PROFILE (for Step 0 self-calibration) ===\n"
        f"{_format_profile(evaluator)}\n"
        f"\n"
        f"=== CANDIDATE PUBLIC PROFILE (to evaluate) ===\n"
        f"{_format_profile(candidate)}\n"
        f"\n"
        f"Evaluate the candidate strictly following your private preference theory.\n"
        f"Output ONLY the JSON object - no markdown fences, no extra commentary."
    )

    return system_message, user_message


# -- API Backend --------------------------------------------------------------

class DeepSeekBackend:
    """Sync DeepSeek (OpenAI-compatible) client with retry + back-off.

    Uses synchronous ``openai.OpenAI`` - no async, no concurrency.
    The pipeline calls this sequentially to respect rate limits.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        temperature: float = 0.0,
    ):
        try:
            from openai import OpenAI
        except ImportError:
            print("Error: 'openai' package is required.  Install with:  pip install openai")
            sys.exit(1)

        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required.\n"
                "  set OPENAI_API_KEY=your_api_key_here\n"
                f"  set OPENAI_BASE_URL={DEFAULT_LLM_BASE_URL}"
            )

        base_url = base_url or os.environ.get("OPENAI_BASE_URL", DEFAULT_LLM_BASE_URL)
        model = model or os.environ.get("OPENAI_MODEL", DEFAULT_LLM_MODEL)

        self.client: OpenAI = OpenAI(
            api_key=api_key, base_url=base_url, timeout=60.0
        )
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.temperature = temperature

        self.total_calls: int = 0
        self.total_tokens: int = 0

        print(f"DeepSeekBackend: model={self.model}  base_url={base_url}")

    def complete_json(
        self,
        system_message: str,
        user_message: str,
        max_tokens: int = 3000,
    ) -> str:
        """Send a chat-completion request.

        Retries on transient errors with exponential back-off (1 s, 2 s, 4 s).
        Returns the raw text content.
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                )
                self.total_calls += 1
                if resp.usage:
                    self.total_tokens += resp.usage.total_tokens

                content = resp.choices[0].message.content
                if content is None:
                    raise ValueError("LLM returned empty content")
                return content

            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)
                    print(
                        f"  [retry {attempt + 1}/{self.max_retries}] "
                        f"{type(exc).__name__}: {exc}  (waiting {delay:.1f}s)"
                    )
                    time.sleep(delay)

        raise RuntimeError(
            f"API call failed after {self.max_retries} retries.  "
            f"Last: {type(last_error).__name__}: {last_error}"
        ) from last_error


# -- JSON Extraction & Validation ---------------------------------------------

def extract_json(text: str) -> dict[str, Any]:
    """Robust JSON extraction - three fallback strategies.

    1. Direct ``json.loads`` on the whole string.
    2. Extract from a `` ```json ``` `` fenced code block.
    3. Grab everything from the first ``{`` to the last ``}``.

    Raises ``ValueError`` if every strategy fails.
    """
    text = text.strip()

    # (1) direct
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # (2) code-block
    m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass

    # (3) first-{ ... last-}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(
        f"Could not extract valid JSON from response (first 300 chars):\n{text[:300]}"
    )


def validate_and_normalise(
    parsed: dict[str, Any],
    evaluator_id: str,
    candidate_id: str,
) -> dict[str, Any]:
    """Schema validation + value clamping.  Returns a clean record.

    Overrides ``evaluator_id`` / ``candidate_id`` with ground-truth to
    guard against LLM hallucination.  Dimension scores and
    ``llm_score`` are clamped to [0, 100].
    """
    # -- top-level keys -------------------------------------------------------
    # Defensive: accept either score field name and keep both in the record.
    if "llm_score" not in parsed and "overall_desirability" in parsed:
        parsed["llm_score"] = parsed["overall_desirability"]
    if "overall_desirability" not in parsed and "llm_score" in parsed:
        parsed["overall_desirability"] = parsed["llm_score"]
    for key in REQUIRED_TOP_KEYS:
        if key not in parsed:
            raise ValueError(f"Missing top-level key: {key!r}")

    # -- dimension_scores -----------------------------------------------------
    dims = parsed["dimension_scores"]
    if not isinstance(dims, dict):
        raise TypeError(f"dimension_scores must be dict, got {type(dims).__name__}")

    for dim in DIMENSIONS:
        if dim not in dims:
            raise ValueError(f"Missing dimension: {dim!r}")
        raw = dims[dim]
        if not isinstance(raw, (int, float)):
            raise TypeError(
                f"Dimension {dim!r} must be numeric, got {type(raw).__name__}: {raw!r}"
            )
        dims[dim] = round(float(max(0.0, min(100.0, raw))), 4)

    # -- llm_score ------------------------------------------------------------
    ls = parsed["llm_score"]
    if not isinstance(ls, (int, float)):
        raise TypeError(
            f"llm_score must be numeric, got {type(ls).__name__}: {ls!r}"
        )
    parsed["llm_score"] = round(float(max(0.0, min(100.0, ls))), 4)

    # -- brief_reason ---------------------------------------------------------
    if not isinstance(parsed["brief_reason"], str):
        raise TypeError(
            f"brief_reason must be string, got {type(parsed['brief_reason']).__name__}"
        )

    # -- cross-check IDs (warn only; then overwrite with ground-truth) --------
    if parsed["evaluator_id"] != evaluator_id:
        print(
            f"  [warn] evaluator_id mismatch: "
            f"expected={evaluator_id}  got={parsed['evaluator_id']}"
        )
    if parsed["candidate_id"] != candidate_id:
        print(
            f"  [warn] candidate_id mismatch: "
            f"expected={candidate_id}  got={parsed['candidate_id']}"
        )

    parsed["evaluator_id"] = evaluator_id
    parsed["candidate_id"] = candidate_id

    return parsed


# -- Scoring Pipeline ---------------------------------------------------------

def _score_one_pair(
    backend: DeepSeekBackend,
    evaluator: dict[str, Any],
    candidate: dict[str, Any],
    theory: str,
) -> dict[str, Any] | None:
    """Score a single evaluator->candidate pair.  Returns the record or ``None``."""
    eid = evaluator["agent_id"]
    cid = candidate["agent_id"]
    sys_msg, usr_msg = build_scoring_messages(evaluator, candidate, theory)

    try:
        raw = backend.complete_json(sys_msg, usr_msg)
        parsed = extract_json(raw)
        record = validate_and_normalise(parsed, eid, cid)
        return record
    except Exception as exc:
        print(f"  [ERROR] {eid} -> {cid}  |  {type(exc).__name__}: {exc}")
        return None


def run_scoring_pipeline(
    profiles: list[dict[str, Any]],
    theories: dict[str, str],
    backend: DeepSeekBackend,
    limit: int | None = None,
    seed: int | None = None,
    workers: int = 5,
) -> list[dict[str, Any]]:
    """Run all opposite-gender dyadic scores **in parallel**.

    Parameters
    ----------
    limit:
        If set, **randomly sample** *limit* evaluators **per gender**
        from the full pool.  ``--limit 10`` -> 10 M x 10 F x 2 = **200 pairs**.
    seed:
        Random seed for reproducible sampling.
    workers:
        Number of parallel threads (default: 5).
    """
    males   = [p for p in profiles if p["gender"] == "male"]
    females = [p for p in profiles if p["gender"] == "female"]

    if limit:
        rng = random.Random(seed)
        males   = rng.sample(males, min(limit, len(males)))
        females = rng.sample(females, min(limit, len(females)))

    print(f"Evaluators: {len(males)} M  {len(females)} F")
    if limit:
        print(f"  M sampled: {[p['agent_id'] for p in males]}")
        print(f"  F sampled: {[p['agent_id'] for p in females]}")

    # Build task list: both directions
    tasks: list[tuple[dict, dict, str]] = []

    male_theory   = theories["male"]
    female_theory = theories["female"]

    for m in males:
        for f in females:
            tasks.append((m, f, male_theory))       # M -> F

    for f in females:
        for m in males:
            tasks.append((f, m, female_theory))     # F -> M

    total = len(tasks)
    print(f"Pairs: {total}  ({len(males)}M x {len(females)}F  x2 directions)")
    print(f"Workers: {workers}  (parallel)")
    print()

    # Parallel execution with thread pool
    results: list[dict[str, Any]] = []
    errors = 0
    lock = threading.Lock()
    t0 = time.time()

    def _score_and_report(ev, ca, th, idx):
        record = _score_one_pair(backend, ev, ca, th)
        with lock:
            nonlocal errors
            elapsed = time.time() - t0
            n_done = len(results) + errors + 1
            if record is not None:
                results.append(record)
            else:
                errors += 1
            rate = n_done / elapsed if elapsed > 0 else 0
            eta = (total - n_done) / rate if rate > 0 else 0
            print(
                f"  [{n_done}/{total}]  "
                f"ok={len(results)}  err={errors}  "
                f"{rate:.1f} pair/s  "
                f"elapsed={elapsed:.0f}s  eta={eta:.0f}s"
            )
        return record

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_score_and_report, ev, ca, th, i): i
            for i, (ev, ca, th) in enumerate(tasks, 1)
        }
        for future in as_completed(futures):
            future.result()  # raise any exception

    elapsed = time.time() - t0
    print()
    print(f"Finished in {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"Successful: {len(results)} / {total}  |  Errors: {errors}")
    print(f"API calls: {backend.total_calls}  |  Tokens: {backend.total_tokens}")
    return results

# -- Persistence --------------------------------------------------------------

def save_scores(scores: list[dict[str, Any]], path: str = OUTPUT_PATH) -> Path:
    """Write score records to JSON, creating parent directories as needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with open(out, "w", encoding="utf-8") as fh:
        json.dump(scores, fh, ensure_ascii=False, indent=2)

    print(f"Saved {len(scores)} records -> {out}")
    return out


# -- CLI ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="LLM Dyadic Scoring Pipeline - Phase 1 pairwise evaluation"
    )
    ap.add_argument(
        "--limit", type=int, default=10,
        help="Randomly sample N evaluators PER GENDER  (default: 10 -> 200 pairs).  "
             "Set to 0 to use the full pool.",
    )
    ap.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducible sampling  (default: different each run)",
    )
    ap.add_argument(
        "--prompts", type=str, default=PROMPTS_PATH,
        help="Path to prompts.json",
    )
    ap.add_argument(
        "--profiles", type=str, default=PROFILES_PATH,
        help="Path to public_profiles.json",
    )
    ap.add_argument(
        "--output", type=str, default=OUTPUT_PATH,
        help="Output path for dyadic_scores.json",
    )
    ap.add_argument(
        "--temperature", type=float, default=DEFAULT_LLM_TEMPERATURE,
        help="LLM temperature",
    )
    ap.add_argument(
        "--model", type=str, default=None,
        help="Override OPENAI_MODEL env var",
    )
    ap.add_argument(
        "--workers", type=int, default=5,
        help="Number of parallel workers  [default: 5]",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help="Print the first prompt + exit (no API call)",
    )

    args = ap.parse_args()

    # -- guard: API key --------------------------------------------------
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY environment variable is required.")
        print("  set OPENAI_API_KEY=your_api_key_here")
        print(f"  set OPENAI_BASE_URL={DEFAULT_LLM_BASE_URL}")
        sys.exit(1)

    # -- load data -------------------------------------------------------
    print("Loading prompts ...")
    theories = load_prompts(args.prompts)
    print(f"  genders: {list(theories)}")

    print("Loading profiles ...")
    profiles = load_profiles(args.profiles)
    print(f"  {len(profiles)} agents")

    # -- dry-run: show first prompt --------------------------------------
    if args.dry_run:
        males   = [p for p in profiles if p["gender"] == "male"]
        females = [p for p in profiles if p["gender"] == "female"]
        if args.limit and args.limit > 0:
            rng = random.Random(args.seed)
            males   = rng.sample(males, min(args.limit, len(males)))
            females = rng.sample(females, min(args.limit, len(females)))

        ev, ca = males[0], females[0]
        sys_msg, usr_msg = build_scoring_messages(ev, ca, theories["male"])
        print("\n" + "=" * 72)
        print("DRY-RUN  -  first prompt (male -> female)")
        print("=" * 72)
        print(f"\n-- system ({len(sys_msg)} chars) --\n{sys_msg[:2000]}...\n")
        print(f"-- user ({len(usr_msg)} chars) --\n{usr_msg}")
        print("=" * 72)
        return

    # -- run -------------------------------------------------------------
    backend = DeepSeekBackend(
        model=args.model,
        temperature=args.temperature,
    )

    scores = run_scoring_pipeline(
        profiles=profiles,
        theories=theories,
        backend=backend,
        limit=args.limit if args.limit > 0 else None,
        seed=args.seed,
        workers=args.workers,
    )

    if not scores:
        print("Error: zero successful scores - check messages above.", file=sys.stderr)
        sys.exit(1)

    save_scores(scores, args.output)

    # -- quick stats -----------------------------------------------------
    llm = [s["llm_score"] for s in scores]
    print(f"\nScore distribution  (n={len(llm)}):")
    print(f"  mean  {sum(llm)/len(llm):.2f}")
    print(f"  min   {min(llm):.2f}")
    print(f"  max   {max(llm):.2f}")


if __name__ == "__main__":
    main()
