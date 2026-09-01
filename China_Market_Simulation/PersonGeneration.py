"""Synthetic profile generation for small matching demos.

The public repository ships toy profiles under ``examples/``.  This module
provides a reproducible generator for users who want to create a fresh synthetic
population without using the private paper artifacts.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np


BASE_MONTHLY_INCOME = 1830
DEFAULT_SEED = 2026
DEFAULT_NUM_MALE = 50
DEFAULT_NUM_FEMALE = 50


def generate_final_profile(agent_id: str, gender: str) -> dict[str, Any]:
    """Generate one synthetic agent profile."""
    raw_edu_options = ["primary_school", "middle_school", "high_school", "university"]
    raw_edu_weights = [0.2775, 0.4059, 0.1749, 0.1418]
    raw_edu = random.choices(raw_edu_options, weights=raw_edu_weights, k=1)[0]

    if raw_edu in ["primary_school", "middle_school"]:
        education_level = "middle_school_and_below"
        edu_phrase = "a middle school education or below"
    elif raw_edu == "high_school":
        education_level = "high_school"
        edu_phrase = "a high school education"
    else:
        education_level = "university_and_above"
        edu_phrase = "a university degree or higher"

    bg_options = ["urban", "rural"]
    bg_weights = [0.5588, 0.4412]
    family_background = random.choices(bg_options, weights=bg_weights, k=1)[0]

    app_options = ["below_average", "average", "attractive"]
    app_weights = [0.15, 0.70, 0.15]
    appearance = random.choices(app_options, weights=app_weights, k=1)[0]

    age_options = list(range(20, 51))
    age_weights = []
    for age_value in age_options:
        if 20 <= age_value <= 24:
            age_weights.append(0.0729)
        elif 25 <= age_value <= 29:
            age_weights.append(0.0935)
        elif 30 <= age_value <= 34:
            age_weights.append(0.0738)
        elif 35 <= age_value <= 39:
            age_weights.append(0.0707)
        elif 40 <= age_value <= 44:
            age_weights.append(0.0856)
        else:
            age_weights.append(0.0901)
    age_weights = np.array(age_weights) / sum(age_weights)
    age = random.choices(age_options, weights=age_weights, k=1)[0]

    if family_background == "rural":
        p_house = 0.244 if age < 30 else (0.747 if age < 44 else 0.889)
    elif age < 30:
        p_house = 0.097 if gender == "male" else 0.064
    elif age < 44:
        p_house = 0.492 if gender == "male" else 0.385
    else:
        p_house = 0.671 if gender == "male" else 0.593

    housing = "owns_house" if random.random() < p_house else "no_house"

    income_ratios = [0.5, 0.8, 1.0, 1.5, 2.0, 3.0]
    if education_level == "university_and_above":
        inc_weights = [0.05, 0.10, 0.20, 0.35, 0.20, 0.10]
    elif education_level == "high_school":
        inc_weights = [0.15, 0.30, 0.35, 0.15, 0.04, 0.01]
    else:
        inc_weights = [0.35, 0.40, 0.18, 0.05, 0.01, 0.01]

    income_ratio = random.choices(income_ratios, weights=inc_weights, k=1)[0]
    actual_monthly_income = int(BASE_MONTHLY_INCOME * income_ratio)
    actual_annual_income = actual_monthly_income * 12

    bg_str = (
        "Both parents have an urban background"
        if family_background == "urban"
        else "Parents are from a rural background"
    )
    house_str = (
        "owns an independent residential property"
        if housing == "owns_house"
        else "currently does not own any real estate"
    )

    short_description = (
        f"A {age}-year-old {gender} with {edu_phrase}. "
        f"Financially, this individual earns a monthly income of "
        f"{actual_monthly_income} RMB (approximately {actual_annual_income} RMB "
        f"per year) and {house_str}. {bg_str}. In terms of physical appearance, "
        f"this person is evaluated as having an {appearance.replace('_', ' ')} "
        "appearance."
    )

    return {
        "agent_id": agent_id,
        "gender": gender,
        "age": age,
        "income_ratio": income_ratio,
        "actual_monthly_income": actual_monthly_income,
        "family_background": family_background,
        "housing": housing,
        "education_level": education_level,
        "appearance": appearance,
        "short_description": short_description,
    }


def generate_population(num_male: int, num_female: int) -> list[dict[str, Any]]:
    """Generate a balanced synthetic population."""
    population: list[dict[str, Any]] = []
    for i in range(1, num_male + 1):
        population.append(generate_final_profile(f"M_{i:03d}", "male"))
    for i in range(1, num_female + 1):
        population.append(generate_final_profile(f"F_{i:03d}", "female"))
    return population


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic matching profiles")
    parser.add_argument("--num-male", type=int, default=DEFAULT_NUM_MALE)
    parser.add_argument("--num-female", type=int, default=DEFAULT_NUM_FEMALE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/generated_profiles.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    if args.num_male < 0 or args.num_female < 0:
        raise ValueError("Population sizes must be non-negative")

    random.seed(args.seed)
    np.random.seed(args.seed)

    population = generate_population(args.num_male, args.num_female)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(population, handle, indent=2, ensure_ascii=False)

    print(
        f"Saved {len(population)} profiles "
        f"({args.num_male} male, {args.num_female} female) to {out_path}"
    )


if __name__ == "__main__":
    main()
