# Mining the Belt – Experiments and results

## 1. Problem

This project addresses the ESA SpOC Mining the Belt challenge. The catalog contains 10,000 asteroids with orbital elements, available material and material type. The mission collects gold, platinum and nickel, while fuel asteroids allow refuelling. The objective is to maximize the smallest of the three collected material totals:

`score = min(gold, platinum, nickel)`

Collecting more of a material that is already abundant does not necessarily improve the score. A route must also respect the mission deadline, transfer times, available deposits and fuel capacity. The model uses a 10,000 m/s delta-v capacity and a mining yield of `min(deposit mass, mining days / 30)`. A deposit with less than one unit can be fully mined in fewer than 30 days. Transfer costs depend on the departure and arrival epochs; they are calculated using PyKEP Lambert solves rather than fixed distances between asteroids.

The original [ESA evaluator](../spoc-mining-mine-the-belt.py) and [catalog](../data/spoc/mining/candidates.txt) were preserved. All scores described as evaluator-verified refer to the local ESA evaluator, not an online leaderboard submission.

## 2. Development and experimental environment

VS Code was used for development and Git/GitHub for version control. Kaggle was used for numerical experiments because the local Windows environment had difficulties loading native numerical libraries. The final Kaggle validation used Miniforge with Python 3.10.22, NumPy 2.2.6, PyKEP 2.6.4, SciPy 1.15.2 and Matplotlib 3.10.0. These versions are recorded in [environment.yml](../environment.yml).

The final notebook reuses a matching environment when available. The following setup history is externally recorded, and the raw output from the failed attempt is not included in the repository. The first execution exposed a Conda discovery problem: Miniforge was installed under `/opt/miniforge3`, not the default Conda location. The setup was corrected, including PyKEP version detection and subprocess environment handling. The next execution passed. Creating the pinned environment from scratch has not been independently tested.

## 3. Initial analysis and greedy construction

The first stage was to understand the catalog, material distribution, reachability and delta-v calculation. The development analysis counted 4,192 gold, 306 platinum, 4,504 nickel and 998 fuel asteroids. Only 29 platinum deposits had mass at least 0.9, compared with 457 gold and 506 nickel deposits. These counts are from the earlier catalog analysis, not a new scan performed for this report. Platinum scarcity motivated broader candidate screening. The first greedy experiments also showed that collecting gold and nickel without platinum gives a zero objective. An early evaluator-verified milestone recorded during development was 2.0261429693375925, before the saved grid baseline. This measurement is externally recorded, and its raw output is not included in the repository. Initial scans were limited to small groups of asteroids before automated candidate selection was introduced.

The [greedy solver](../algorithms/greedy_solver.py) constructs a route one stop at a time. Material priority helps balance the collected resources. Fuel handling, multiple transfer durations and mining simulation were added as the route construction developed. Later versions considered candidate yield, time, transfer cost and net refuelling gain. Partial mining made it possible to use the remaining mission time instead of requiring every stop to have a full mining period.

Greedy construction is useful for obtaining a feasible route quickly, but an attractive next stop can lead to expensive or impossible transfers later. This motivated the later search methods.

## 4. Parameter search and genetic algorithm

The greedy solver was tested with different starting asteroids, fuel thresholds and candidate limits. The combined grid used 5 starts, 3 thresholds and 3 limits (45 configured combinations). The saved baseline uses start ID 300, fuel threshold 5000 and candidate limit 2000. Its score is 3.6534411595640117.

The [genetic algorithm](../algorithms/genetic_algorithm.py) searches these same three parameters, rather than directly evolving complete asteroid routes. It uses tournament selection, crossover, mutation and elitism. The configured population is 10, with 5 generations, seed 42, tournament size 3 and mutation probability 0.2 per parameter. The development session recorded a best GA fitness of 3.6534411595640117 with parameters [300, 5000, 2000], matching the grid baseline; this measurement is externally recorded, and the raw generation output is not included in the repository. A separate GA winner is not preserved in the repository, so the saved baseline should not be presented as evidence that GA outperformed grid search.

The baseline JSON records 3.844848218000152 seconds for the selected greedy run. The timer stops before ESA evaluation and excludes the complete grid search.

## 5. Beam search and local improvements

[Beam search](../algorithms/beam_search.py) keeps several partial routes instead of committing to a single greedy choice. Each state tracks the current asteroid, mission time, remaining delta-v, collected materials and visited asteroids. Candidate ranking and diversity help avoid retaining only nearly identical routes. The saved beam configuration uses width 8, branch factor 6, candidate limit 2000, maximum scans 128 and partial mining.

An early beam snapshot scored 3.796005671644. The later saved beam route scored 3.846180920595038. Their recorded runtimes are 11.501647865999985 and 10.064521268000135 seconds, respectively. The beam save script includes route validation in the timed run. These historical measurements do not provide a controlled benchmark against greedy.

Local searches then replaced short sections of the route while preserving useful prefixes or fixed endpoints. Three-stop tail search, extended tail search, gold-stop probes, two-stop replacement, middle-route timing, anchored replacement and Pareto tail search were explored. Lambert caching avoids repeating identical transfer calculations. Optimistic bounds reject branches that cannot reach the target under the assumed remaining resources and time. These bounds guide a limited search; they do not establish global optimality.

The three-stop result improved the score to 3.8631533739384336.

## 6. Catalog-wide candidate selection

Restricting candidates to an initial range of IDs can miss useful asteroids elsewhere in the catalog. Catalog-wide shortlisting screens the complete catalog and retains a manageable set for more expensive transfer calculations. This is not exhaustive evaluation of every possible route.

The catalog-wide result scored 4.151473504756365. Early-gold and middle-gold searches improved it to 4.27907823625441 and 4.320457054847707. These searches addressed material imbalance by changing selected stops and checking whether the rest of the route remained feasible.

## 7. Global multi-start beam search

The largest score improvement came from [global multi-start beam search](../optimization/global_multistart_beam.py). Instead of repeatedly modifying the same route, it constructs routes from multiple starting states across the mission. Its configured settings include 12 starts, beam width 32, up to 45 levels, a 160,000 Lambert-solve cap and a 600-second time cap. Sample transfer durations are 8, 14, 24, 36, 56 and 84 days.

The saved result scored 8.75296423786425 with 44 visited asteroids, compared with 23 in the previous saved middle-gold route. It finished on day 1822 with 522.554590 m/s remaining delta-v. This was an improvement of about 4.432507 score units over the previous milestone.

## 8. Fuel-aware route refinement

The global route became the starting point for more focused searches. Four-stop suffix replacement, progressive widening and adaptive solve-budget allocation were explored. A six-stop suffix search used fuel lookahead and beam width 48. It produced a score of 8.772906374408777.

The four-stop incumbent refinement used the six-stop solution as its source and beam width 64. It improved the score to 8.839573041075445, but reduced terminal fuel to 210.324300 m/s. This shows why fuel and score should be reported separately. The six-stop and four-stop results are listed here in route dependency order, although their JSON files were committed in a different order.

Middle-route repair explored one- and two-refuelling-stop alternatives and downstream retiming. Completion-aware search retained alternatives based on their ability to complete the later route, rather than fuel alone. A state with more fuel is not necessarily better if its timing makes the final transfers infeasible.

## 9. Joint fuel, platinum and nickel search

The [joint search](../optimization/joint_fuel_platinum_nickel.py) considers refuelling, platinum and nickel choices together. It checks the time and fuel needed to complete the final stop before discarding promising intermediate states. The configured overall limits are 160,000 Lambert solves and 600 seconds, with separate joint, nickel and validation allocations.

The saved joint result reached 8.86700662229325 with 44 asteroids, ending on day 1827 with 1299.4982727751903 m/s remaining delta-v. Gold exceeded 9, while nickel remained the limiting material.

## 10. Additional searches without a new record

Three reconstruction variants were implemented after the main route had been established:

- Incumbent-seeded large neighborhood search (`70cb9dc`): remove and rebuild windows of the existing route.
- Adaptive rejoin-guided large neighborhood search (`dbd58c8`): widen the repair search and prioritize reconnection to the existing route.
- Prefix-seeded global beam search (`e4ae7be`): combine fresh starts with fixed prefixes and fuel-aware reconstruction.

These variants did not produce a new saved record and were removed from the final working tree in `e33ebea`. Their implementations remain in Git history. Their removal does not erase the experimental work. Other retained local-search variants have no separate winning JSON; that alone does not prove that every trial failed.

The following measurements are externally recorded in earlier Kaggle outputs shared during development. The raw run logs are not included in the repository.

| Run | Actual fresh Lambert solves | Runtime (s) | Outcome |
|---|---:|---:|---|
| LNS smoke test | 688 | 1.162 | Incumbent retained |
| LNS full run | 46,279 | 22.903 | Incumbent retained |
| Adaptive LNS | 45,767 | 29.968 | Incumbent retained |

The full LNS run emitted 260 complete repairs and retained an archive containing the incumbent. Adaptive LNS used a 46,279-call limit, generated 12 unique internal repairs and rejected all 12 from its archive. Its 57,567 cache hits and 48,436 insufficient-fuel events illustrate the amount of repeated and infeasible work. These are diagnostic counts, not counts of unique asteroids. Both runs missed the target of 9.4. The actual solve counts are close but the runs are not identical workloads or controlled equal-time benchmarks.

Further prefix-seeded beam experiments compared historical starts, fixed prefixes and a discovery-enhanced variant. The development session recorded 130,386, 122,658 and 143,666 fresh solves respectively, with runtimes of approximately 38.52, 39.91 and 91.62 s. The historical-start control screened a best score of 8.752964; the two prefix variants retained the existing 8.867007 score. These figures are externally recorded in the development-session notes. Their raw outputs are not included in the repository. No new verified record resulted. The different search effort prevents a strict equal-budget performance conclusion.

The unsuccessful variants were removed to keep the final repository focused on the methods used for the saved solution. Their bounded failures do not establish that a higher score is impossible.

## 11. Continuous timing optimization

Integer-day transfer and mining schedules leave some flexibility in the timing of a fixed route. The [whole-route timing experiment](../experiments/whole_route_timing.py) uses constrained SciPy SLSQP to reduce the finish day while preserving asteroid order and material totals. Its default solve allowance is 5,000, with an optional additional 1,000-call repair allowance. Larger experimental budgets were also explored.

Three timing approaches were considered: shortening the final stay, retiming the route with a terminal-fuel reserve, and retiming without that extra reserve. Some numerical candidates violated feasibility or the additional reserve requirement. They were not accepted without exact replay. Bounded repair rechecked candidates using the physical route constraints and material requirements. Repair B rechecked the rejected schedule as it was after removing the extra terminal fuel reserve. The replay still required a feasible route and preserved the material totals.

The final saved repair B keeps the same 44 asteroid IDs in the same order and the same objective score as the joint result. It finishes on day 1820.0948789031534, about 6.905121 days earlier, with only about 0.325314 m/s less terminal delta-v. A final platinum–nickel pair search explored fractional timing and alternative deposits but did not produce a new saved winner. The configured target of 9.000001 was not reached by a saved solution.

### Measured timing runs and selection

These timing measurements are externally recorded. The historical Kaggle notebook and its raw outputs are not included in the repository. That notebook (cell index 311, zero-based) records the command `python -B -u -m experiments.whole_route_timing --solves 50000 --repair --export-prefix /kaggle/working/continuous-repair`. The base budget was 50,000 calls plus 1,000 for repair. The actual total was 26,264 calls in 12.280 s, including 315 repair calls. Both SLSQP searches reached their iteration limit; the best feasible schedules were retained rather than accepting the last numerical iterate automatically.

| Schedule | Finish day | Days recovered | Terminal delta-v (m/s) | Minimum landing delta-v (m/s) |
|---|---:|---:|---:|---:|
| Joint baseline | 1827 | 0 | 1299.498273 | 133.367895 |
| A: fixed transfers | 1826.421272 | 0.578728 | 1299.498273 | 133.367895 |
| B: before repair | 1826.421272 | 0.578728 | 1299.498273 | 133.367895 |
| C: before repair | 1825.421465 | 1.578535 | 1141.003001 | 133.367895 |
| B: repaired | 1820.094879 | 6.905121 | 1299.172958 | 547.772429 |
| C: repaired | 1817.048583 | 9.951417 | 0.000320 | 0.000320 |

All listed schedules preserved the material objective within numerical precision. B was selected because C, although faster, ended with almost no fuel margin. B also improved the minimum landing margin compared with the joint baseline. This is a secondary engineering preference, not a demonstrated robustness guarantee or a change to the ESA objective. The historical notebook records the B and C exports; the saved B route was subsequently replayed independently (cell index 314).

## 12. Saved result comparison

Material quantities and delta-v below are rounded for readability. Full values and route arrays are stored in [results](../results/). Counts include the starting asteroid. The earlier beam snapshot is preserved in Git rather than as a separate current JSON.

| Method | Save commit | Score | Gold | Platinum | Nickel | Stops | Final day | Remaining delta-v (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy baseline | `99b69c2` | 3.653441159564 | 3.822636 | 3.720555 | 3.653441 | 22 | 1820 | 6565.941660 |
| Early beam | `268e431` | 3.796005671644 | 4.411258 | 3.796006 | 4.149745 | 21 | 1749 | 218.976264 |
| Beam | `2dc34e9` | 3.846180920595 | 4.206623 | 3.846181 | 3.975338 | 21 | 1820 | 733.363118 |
| Three-stop | `dd11f7e` | 3.863153373938 | 3.865725 | 3.863153 | 3.874336 | 21 | 1806 | 898.933589 |
| Catalog-wide | `edfa716` | 4.151473504756 | 4.151474 | 4.466608 | 4.429317 | 23 | 1824 | 440.747772 |
| Early gold | `8d0aa7b` | 4.279078236254 | 4.279078 | 4.417325 | 4.429317 | 23 | 1824 | 440.747772 |
| Middle gold | `a20c9a2` | 4.320457054848 | 4.320457 | 4.417325 | 4.429317 | 23 | 1824 | 320.384236 |
| Global multi-start | `9c9f17f` | 8.752964237864 | 8.772906 | 8.866397 | 8.752964 | 44 | 1822 | 522.554590 |
| Six-stop suffix | `20ac44f` | 8.772906374409 | 8.772906 | 8.799730 | 8.852964 | 44 | 1827 | 1349.807796 |
| Four-stop refinement | `e653a20` | 8.839573041075 | 8.839573 | 8.866397 | 8.852964 | 44 | 1827 | 210.324300 |
| Joint search | `ddbbc0d` | 8.86700662229325 | 9.006240 | 8.899730 | 8.867007 | 44 | 1827 | 1299.498273 |
| Continuous repair B | `a3c8b8d` | 8.86700662229325 | 9.006240 | 8.899730 | 8.867007 | 44 | 1820.094879 | 1299.172958 |

The final score is approximately 142.7% higher than the saved greedy baseline. This compares saved solutions, not equal-runtime algorithm benchmarks.

## 13. Final solution and validation

The selected solution is [continuous_repair_best_result.json](../results/continuous_repair_best_result.json). It preserves the best collected-material score and completes the mission earlier than the joint solution. Finish time and remaining fuel are secondary comparison criteria, not additional terms in the ESA objective.

| Quantity | Verified value |
|---|---:|
| Gold | 9.006239707742111 |
| Platinum | 8.899730418264546 |
| Nickel | 8.86700662229325 |
| Score | 8.86700662229325 |
| Visited asteroids | 44 |
| Final day | 1820.0948789031534 |
| Remaining delta-v | 1299.172958433065 m/s |

The [validation notebook](../notebooks/final_validation.ipynb) replays the saved route and compares the calculated result with the stored values. The [executed Kaggle notebook](../notebooks/final_validation_executed.ipynb) contains the actual outputs. Full-route replay and saved-result comparison passed. Equality and inequality constraints passed.

The [minimization wrapper](../minimization.py) returns the equivalent negative objective, -8.86700662229325, while preserving the constraints. This is a sign conversion, not a separate optimization result.

The unit suite passed all 101 tests across 21 modules in 2.643 seconds. The tests cover candidate selection, caching, budget handling, fuel feasibility, pruning, route reconstruction, timing and result validation. The test runtime is not the total optimization runtime. Passing tests and route replay provide evidence of correctness for the tested cases, not proof that the software has no defects.

### Final attempts to improve the score

The earlier route analysis identified the late first platinum stop (asteroid 4397, day 934 in the integer schedule) and the nearly exhausted nickel deposits as important bottlenecks. The final nickel stop 6791 could be shortened to about 22.4213 mining days without losing yield. Timing alone could not increase the total available nickel in the same set of deposits.

The last pair experiment kept the first 42 stops and tested alternatives to platinum 1033 and nickel 6791. The development-session output recorded 20 distinct platinum and 85 nickel candidates, 500 platinum trials, 16,700 nickel trials and 11,912 Lambert calls out of 20,000 (0.649 s). No verified replacement finalist was found. The search used 9.000001 as its target, and the final success check required a verified score strictly above 9. The selected pair remained unchanged. These measurements are externally recorded in the earlier session notes, and their raw outputs are not included in the repository. They show the result of this limited search, not impossibility of reaching 9.

### Test evidence and repository organization

Commit `c70fa52` reorganized the repository into `core`, `algorithms`, `optimization`, `experiments`, `results`, `scripts` and `tests`. The first validation notebook was added in `5cd0cdf`, and the executed notebook was added in `d20e483`. The original evaluator and catalog were preserved. The earlier post-reorganization Kaggle test run passed 85 tests in 2.380 s. After the timing experiments, the historical notebook (cell index 319) records 101 tests passing in 2.599 s. Both earlier test runs are externally recorded, and their raw outputs are not included in the repository. The final executed notebook records 101 tests in 2.643 s. The final notebook is intended to replay the saved solution, not rerun the entire optimization history.

Important commits include `a3c8b8d` (final repair result), `36fbdab` (minimization wrapper), `5cd0cdf` (environment and validation notebook), `fe2e668` (Kaggle environment detection), `d20e483` (executed notebook) and `59732cd` (simplified notebook explanations). The latter changes only explanatory Markdown according to the repository audit.

## 14. Limitations and conclusion

The searches use candidate shortlists, bounded beams, sampled times, heuristic rankings and limited computational budgets. Platinum is particularly scarce in the catalog relative to gold and nickel, and orbital accessibility further restricts feasible choices. Improving one resource can consume time or fuel needed for another. The final score is the best evaluator-verified score found by this project, not a proven global optimum.

Complete historical run logs, hardware details, per-seed comparisons and actual solve counts for many searches are not preserved in Git. Configured budgets must not be reported as measured work. The final route has been verified using the local ESA evaluator; no online leaderboard score or rank is claimed. Exact regeneration of the final route by repeating the full search and installation of the pinned environment from scratch have not been demonstrated by the final notebook.

The project progressed from greedy construction to broader route search, focused fuel-aware refinement and continuous timing. The final result was selected after the last pair-search experiment, and further optimization was stopped in favor of validation and documentation.

### Evidence used for this report

Saved JSONs and Git history provide the main milestone results and implementation chronology. The executed validation notebook provides final verification. Historical Kaggle notebook `mining-the-belt.ipynb` and earlier pasted execution logs provide additional measured runs; the historical notebook is retained separately from the submission repository. Earlier session notes are explicitly identified where raw output was not independently recovered. No new optimization runs were performed to prepare this report.
