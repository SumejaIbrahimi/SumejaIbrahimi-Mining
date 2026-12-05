# Mining the Belt

An algorithmic solution to the European Space Agency (ESA) Space Optimisation Competition (SpOC) challenge **Mining the Belt**, developed as a Data Structures and Algorithms course project.

## Problem

The challenge is to plan a spacecraft mining mission using a catalog of 10,000 asteroids. The spacecraft collects gold, platinum and nickel, and visits fuel asteroids to replenish its available delta-v.

The objective is to maximize the smallest of the three collected material totals:

`score = min(gold, platinum, nickel)`

The mission has a 1,827-day window and a delta-v capacity of 10,000 m/s. Transfers must fit the available time and fuel. The yield from a mining stop is `min(deposit mass, mining days / 30)`. The original ESA evaluator uses PyKEP for orbital transfer calculations.

## Approach

The project was developed incrementally, starting with a greedy solution and comparing progressively more advanced search methods.

- **Greedy and multi-start greedy:** select reachable asteroids using material balance, transfer cost and fuel availability; compare different starting points and parameters.
- **Grid search:** test combinations of starting asteroid, fuel threshold and candidate limit to select the saved greedy baseline parameters.
- **Genetic algorithm:** explore combinations of greedy solver parameters using selection, crossover, mutation and elitism.
- **Beam search:** retain multiple promising partial routes rather than committing to a single greedy choice.
- **Global multi-start beam search:** explore a wider range of starting points and route alternatives.
- **Local route refinement:** improve selected route segments through asteroid replacements, fuel-aware suffix search and joint material optimization.
- **Continuous timing optimization:** use SLSQP to adjust arrival and mining times while keeping the asteroid order and material totals. Check candidate schedules through route replay.

Additional experiments with large neighborhood search and prefix-seeded beam search did not produce a new saved record. These attempts and their limitations are discussed in the [experimental report](docs/experimental_results.md).

## Results

| Saved solution | Score |
| --- | ---: |
| Greedy baseline | 3.653441159564 |
| Beam search | 3.846180920595 |
| Catalog-wide beam search | 4.151473504756 |
| Global multi-start beam | 8.752964237864 |
| Four-stop incumbent refinement | 8.839573041075 |
| Joint fuel, platinum and nickel refinement | 8.867006622293 |
| Final continuous timing repair | 8.867006622293 |

The final solution improves the saved greedy baseline by approximately 142.7%. Continuous timing repair preserves the best score while shortening the mission by approximately 6.905 days compared with the joint refinement route.

### Final solution

| Metric | Value |
| --- | ---: |
| Gold | 9.006239707742111 |
| Platinum | 8.899730418264546 |
| Nickel | 8.867006622293250 |
| Score | 8.86700662229325 |
| Equivalent minimization objective | -8.86700662229325 |
| Asteroids visited | 44 |
| Mission duration (days) | 1820.0948789031534 |
| Remaining delta-v (m/s) | 1299.172958433065 |

The final route is stored in [continuous_repair_best_result.json](results/continuous_repair_best_result.json). It passed full-route replay and the original local ESA evaluator's constraint checks. The score was verified locally. The project has no confirmed online leaderboard submission. Candidate shortlists, bounded beams and limited search budgets leave some possible routes unexplored, so the search does not establish global optimality.

## Repository structure

```text
core/           Mission state, reachability and shared paths
algorithms/     Greedy, genetic and beam search implementations
optimization/   Route refinement and global search methods
experiments/    Experimental search and timing procedures
results/        Saved solutions and intermediate results
tests/          Automated unit tests
scripts/        Data analysis and result-generation scripts
notebooks/      Reproducible validation and executed notebook
docs/           Experimental report
```

The original evaluator is `spoc-mining-mine-the-belt.py`, and the asteroid catalog is in `data/spoc/mining/candidates.txt`. The `minimization.py` module provides the equivalent negative objective without changing the original evaluator.

## Environment and setup

The final validation was performed in Kaggle using a Conda environment with the following versions:

| Dependency | Version |
| --- | --- |
| Python | 3.10.22 |
| PyKEP | 2.6.4 |
| NumPy | 2.2.6 |
| SciPy | 1.15.2 |
| Matplotlib | 3.10.0 |

Clone the repository and create the environment using the supplied specification:

```bash
git clone https://github.com/SumejaIbrahimi/SumejaIbrahimi-Mining.git
cd SumejaIbrahimi-Mining
conda env create -f environment.yml
conda activate esa-mining
```

Run commands from the repository root because the original evaluator uses a relative path to the asteroid catalog. A fresh environment creation from the YAML file has not been independently tested; the listed versions were verified in the working Kaggle environment.

## Validation and testing

To evaluate the final saved route from a terminal, run this command from the repository root in the configured environment:

```bash
python -B minimization.py
```

The command reports the ESA evaluator score, its equivalent negative objective and the constraint status. The [validation notebook](notebooks/final_validation.ipynb) also replays the complete route, checks the replayed material totals, final day and remaining delta-v against the saved values, and runs the automated test suite.

The [executed notebook](notebooks/final_validation_executed.ipynb) contains the recorded output of the successful Kaggle run.

To run the unit tests from the repository root in the configured environment:

```bash
python -m unittest discover -s tests -v
```

The final recorded run passed **101 tests across 21 test modules in 2.643 seconds**. The route replay and equality and inequality constraint checks also passed. These checks validate the saved solution and tested functionality; they do not prove that every possible route is explored.

## Experimental documentation

See [Experimental results](docs/experimental_results.md) for the development history, algorithm configurations, intermediate scores, unsuccessful experiments, timing measurements and final solution selection.

The saved route can be validated independently of the optimization process. Re-running the full search is not required to check the final result, and identical search outcomes are not guaranteed across environments or time-limited runs.

## Acknowledgment

This project uses the original ESA SpOC Mining the Belt challenge evaluator and asteroid catalog as the basis for its optimization and validation.
