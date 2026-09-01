# LLM-ABM Bipartite Matching

This repository contains public research code for an LLM-agent-based
bipartite matching simulator. Agents meet opposite-side candidates, ask an
LLM to score the encountered dyad, and use decentralized proposal policies to
form temporary and permanent matches.

The public release is intended for mechanism inspection, extension, and small
demo runs. It does not include private paper artifacts such as the 50x50
modeled agent set, cached dyadic score table, preference rankings, manuscript
files, figures, or experiment result directories.

## What Is Included

- Local Logistic-UCB matching agents in `China_Market_Simulation/bandit/`.
- Encounter-time online LLM scoring through `OnlineLLMScoreProvider`.
- Optional strict cached-score provider for user-supplied score files.
- Gale-Shapley and Axtell-Kimbrough baseline implementations.
- A toy profile population in `examples/demo_profiles.json`.
- Demo scripts for online matching and policy ablations.
- Unit tests for core mechanics and public defaults.

## Default Configuration

The default LLM-ABM parameters match the main experiment configuration used by
the paper:

| Parameter | Default |
| --- | --- |
| Context setting | `dyadic_compact` |
| Proposal policy | `bandit_ucb` |
| Total rounds | `500` |
| Candidate set size | `25` |
| Reservation utility | `0.25` |
| Lock probability | `0.05` |
| Epsilon utility threshold | `0.01` |
| UCB beta | `1.0` |
| L2 lambda | `1.0` |
| Proposal costs | `0.0` |
| Acceptance prior | `0.5` |

These values live in `China_Market_Simulation/bandit/defaults.py` and are used by
the CLI and demos. Demo scripts override the number of rounds and candidate
set size to keep toy runs inexpensive.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your API key:

```bash
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.deepseek.com/v1
OPENAI_MODEL=deepseek-v4-pro
```

The `.env` file is ignored by git. Do not commit real API keys.

## Online Matching Demo

The default public run scores dyads when agents encounter each other. Scores
are cached after the first call so repeated encounters do not re-query the API.

```bash
bash examples/run_online_demo.sh
```

Outputs are written to `outputs/`, including `outputs/online_score_cache.json`
and `outputs/online_demo_result.json`.

## Policy Ablation Demo

This demo compares `bandit_ucb`, `utility_only`, and `random_eligible` on the
toy population. It uses online scoring with a shared cache.

```bash
bash examples/run_policy_ablation_demo.sh
```

The demo is for mechanism inspection only and is not expected to reproduce the
paper's main table.

## Manual CLI Usage

```bash
python -m China_Market_Simulation.bandit.bandit_matching \
  --profiles examples/demo_profiles.json \
  --utility-provider online \
  --scores outputs/online_score_cache.json \
  --rounds 20 \
  --candidate-set-size 3 \
  --seed 42
```

To run with a user-provided score cache instead of online API calls:

```bash
python -m China_Market_Simulation.bandit.bandit_matching \
  --profiles examples/demo_profiles.json \
  --utility-provider cached \
  --scores path/to/your_scores.json
```

Cached score records must contain directional `evaluator_id`, `candidate_id`,
and `llm_score` fields. Missing cached dyads raise an error instead of silently
inventing scores.

## Pairwise Scoring Utility

The scoring pipeline can build directional score files directly:

```bash
python -m China_Market_Simulation.scoring_pipeline \
  --profiles examples/demo_profiles.json \
  --prompts China_Market_Simulation/prompts.json \
  --output outputs/dyadic_scores.json \
  --limit 0
```

## Tests

```bash
python -m unittest discover -s China_Market_Simulation/tests
```

The tests use injected or cached scoring and do not call external APIs.

## Reproducing Paper Numbers

The public repository does not contain the private artifact bundle used for the
paper's numerical tables. The paper experiments used cached 50x50 dyadic
scores to reduce API cost and keep repeated random-seed comparisons exactly
comparable. This public repository exposes the same mechanism and interfaces,
while the full artifact-level reproduction remains in the private research
archive.

## Citation

Please cite the accompanying paper if you use this code in academic work. Add
the final BibTeX entry here once the paper metadata is fixed.

## License

Add the project license selected by the maintainers before publishing this
repository.
