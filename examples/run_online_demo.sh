#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p outputs

python -m China_Market_Simulation.bandit.bandit_matching \
  --profiles examples/demo_profiles.json \
  --utility-provider online \
  --scores outputs/online_score_cache.json \
  --rounds 20 \
  --candidate-set-size 3 \
  --seed 42 \
  --output outputs/online_demo_result.json
