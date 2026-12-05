"""Evaluate a saved route using the equivalent negated ESA objective.

This script applies an objective sign transformation only. It runs no
optimization and does not verify an ESA online leaderboard score.
"""

import json
import os
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
DEFAULT_SOLUTION = ROOT / "results" / "continuous_repair_best_result.json"


def minimization_fitness(evaluator, chromosome):
    """Return the evaluator's fitness vector with only its objective negated."""
    objective, *constraints = evaluator.fitness(chromosome)
    return [-objective, *constraints]


def main():
    with DEFAULT_SOLUTION.open(encoding="utf-8") as file:
        saved = json.load(file)
    solution = saved["arrival_times"] + saved["mining_times"] + saved["visited_asteroids"]

    # The evaluator loads its asteroid catalog relative to the working directory.
    previous_directory = Path.cwd()
    try:
        os.chdir(ROOT)
        esa = runpy.run_path(str(ROOT / "spoc-mining-mine-the-belt.py"))
    finally:
        os.chdir(previous_directory)

    evaluator = esa["udp"]
    chromosome = esa["convert_to_chromosome"](solution)
    objective, *constraints = minimization_fitness(evaluator, chromosome)
    equality_count = evaluator.get_nec()
    equalities = constraints[:equality_count]
    inequalities = constraints[equality_count:]
    equalities_pass = len(equalities) == equality_count and all(
        value == 0 for value in equalities
    )
    inequalities_pass = len(inequalities) == evaluator.get_nic() and all(
        value <= 0 for value in inequalities
    )

    print(f"Original maximization score: {float(-objective)}")
    print(f"Equivalent minimization objective: {float(objective)}")
    print(f"Equality constraints: {'PASS' if equalities_pass else 'FAIL'}")
    print(f"Inequality constraints: {'PASS' if inequalities_pass else 'FAIL'}")
    return 0 if equalities_pass and inequalities_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
