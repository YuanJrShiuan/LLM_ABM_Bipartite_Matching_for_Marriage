# LLM-ABM Bipartite Matching for Marriage Markets

This project implements a decentralized marriage-market simulator in which
LLM-based agents evaluate potential partners, interact locally, learn from
acceptance feedback, and form matches over repeated market rounds.

The core model combines:

- pairwise LLM scoring at encounter time;
- local contextual Logistic-UCB learning for proposal decisions;
- utility-only and random-eligible ablation policies;
- Gale-Shapley and Axtell-Kimbrough baseline mechanisms.

The repository includes a small toy market so the full pipeline can be tested
without any generated research datasets.

## Installation

```bash
git clone git@github.com:YuanJrShiuan/LLM_ABM_Bipartite_Matching_for_Marriage.git
cd LLM_ABM_Bipartite_Matching_for_Marriage

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a local `.env` file:

```bash
cp .env.example .env
```

Then edit `.env`:

```bash
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-v4-pro
```

The project uses the OpenAI-compatible chat-completions interface. DeepSeek is
the default backend, but any compatible provider can be used by changing
`OPENAI_BASE_URL` and `OPENAI_MODEL`.

## Quick Start

Run a small online LLM-ABM matching demo:

```bash
bash examples/run_online_demo.sh
```

The demo uses `examples/demo_profiles.json`, scores newly encountered dyads
with the configured LLM, and writes outputs under `outputs/`.

Run the three proposal policies on the same toy market:

```bash
bash examples/run_policy_ablation_demo.sh
```

The ablation compares:

- `bandit_ucb`: contextual Logistic-UCB proposal index;
- `utility_only`: proposal ranking by current LLM utility only;
- `random_eligible`: uniform random choice among candidates above the utility threshold.

Generated outputs and score caches are ignored by git.

## Agent Modeling

Each agent is represented by a public profile and an internal evaluation rule.
The public profile is a JSON object with observable attributes such as age,
income, family background, housing, education, appearance, and a short natural
language description. The toy profiles in `examples/demo_profiles.json` show
the required schema.

Preference modeling is implemented through `China_Market_Simulation/prompts.json`.
The prompts define gender-specific evaluation theories and ask the LLM to
return directional scores for a concrete evaluator-candidate encounter. Because
scores are directional, the valuation from `M_001` to `F_001` can differ from
the valuation from `F_001` to `M_001`.

The public LLM-ABM path does not require precomputed complete preference lists.
When a candidate is first encountered, the simulator calls the configured LLM,
stores the dyadic score in a cache, and lets the proposing agent update its
local acceptance model from observed accept/reject feedback. Users can modify
the toy profiles, prompts, or `PersonGeneration.py` to define a different
market population.

## Main LLM-ABM CLI

```bash
python -m China_Market_Simulation.bandit.bandit_matching \
  --profiles examples/demo_profiles.json \
  --utility-provider online \
  --scores outputs/online_score_cache.json \
  --proposal-policy bandit_ucb \
  --rounds 20 \
  --candidate-set-size 3 \
  --seed 42
```

By default, the simulator uses online encounter-time scoring: when an agent
meets a candidate whose directional score is not cached, the model calls the
LLM and stores the returned score. Subsequent encounters with the same directed
dyad reuse the cache.

To run from a complete user-supplied cache instead:

```bash
python -m China_Market_Simulation.bandit.bandit_matching \
  --profiles examples/demo_profiles.json \
  --utility-provider cached \
  --scores path/to/dyadic_scores.json
```

Cached records must contain:

```json
{
  "evaluator_id": "M_001",
  "candidate_id": "F_001",
  "llm_score": 75.0
}
```

Scores are directional: `M_001 -> F_001` and `F_001 -> M_001` are different
utilities. Missing cached dyads raise an error.

## Pairwise Scoring

You can create a dyadic score file directly:

```bash
python -m China_Market_Simulation.scoring_pipeline \
  --profiles examples/demo_profiles.json \
  --prompts China_Market_Simulation/prompts.json \
  --output outputs/dyadic_scores.json \
  --limit 0
```

Use `--dry-run` to inspect the first assembled prompt without calling the API:

```bash
python -m China_Market_Simulation.scoring_pipeline \
  --profiles examples/demo_profiles.json \
  --prompts China_Market_Simulation/prompts.json \
  --dry-run
```

## Baselines

Run Gale-Shapley on a complete dyadic score file:

```bash
python -m China_Market_Simulation.gs_matching \
  --input outputs/dyadic_scores.json
```

Run Axtell-Kimbrough decentralized matching:

```bash
python -m China_Market_Simulation.axtell_matching \
  --input outputs/dyadic_scores.json \
  --lock-prob 0.05 \
  --periods 500 \
  --iterations 10 \
  --seed 42
```

Both baselines require a complete score table over the market being evaluated.

## Repository Layout

```text
China_Market_Simulation/
  bandit/
    agent.py              # Agent state, context features, Logistic-UCB learning
    bandit_matching.py    # Decentralized LLM-ABM matching loop and CLI
    defaults.py           # Shared default parameters
    utility_provider.py   # Online and cached utility providers
  scoring_pipeline.py     # Pairwise LLM scoring pipeline
  gs_matching.py          # Gale-Shapley baseline
  axtell_matching.py      # Axtell-Kimbrough baseline
  PersonGeneration.py     # Synthetic profile generator
  prompts.json            # Gender-specific scoring prompts
examples/
  demo_profiles.json
  run_online_demo.sh
  run_policy_ablation_demo.sh
```

## Tests

```bash
python -m unittest discover -s China_Market_Simulation/tests
```

The tests use injected or cached scorers and do not call external APIs.

## Using Your Own Market

Prepare a JSON array of profiles with the fields used by
`examples/demo_profiles.json`:

- `agent_id`
- `gender`
- `age`
- `actual_monthly_income`
- `family_background`
- `housing`
- `education_level`
- `appearance`
- `short_description`

Agent IDs should make sides easy to identify, for example `M_001` and `F_001`.
The current simulator assumes a two-sided male/female market.

## Notes

- Keep real API keys only in `.env`.
- Online LLM scoring can be expensive for large markets; use cache files to
  resume interrupted runs and avoid repeated calls.
- Complete cached-score baselines require both directions for every cross-side
  dyad.

## Citation

If you use this code in academic work, please cite the accompanying paper.
Citation metadata will be added after publication.

## License

License terms will be added by the project maintainers.
