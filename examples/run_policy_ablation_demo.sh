#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p outputs

for policy in bandit_ucb utility_only random_eligible; do
  python -m China_Market_Simulation.bandit.bandit_matching \
    --profiles examples/demo_profiles.json \
    --utility-provider online \
    --scores outputs/policy_ablation_score_cache.json \
    --proposal-policy "$policy" \
    --rounds 20 \
    --candidate-set-size 3 \
    --seed 42 \
    --output "outputs/policy_ablation_${policy}.json"
done
