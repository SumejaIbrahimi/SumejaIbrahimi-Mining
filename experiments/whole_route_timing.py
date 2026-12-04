"""Measure recoverable mission time on the fixed, protected asteroid sequence."""

import argparse
from functools import lru_cache
import json
import math
from time import perf_counter
from unittest.mock import patch

from experiments.terminal_nickel_timing import MISSION_END, PROTECTED_SCORE, SOURCE
from optimization.four_stop_suffix_search import (
    MAX_SOLVES, Budget, SearchLimit, TANK, candidate, check_result,
)


LEGS = 43
TOTAL_CALLS = 5000
REPLAY_AND_VALIDATE = 3 * LEGS
BASELINE_CALLS = 4 * LEGS
RESERVED_CALLS = BASELINE_CALLS + 3 * REPLAY_AND_VALIDATE + 2 * LEGS
CHECKPOINTS = (10, 25, 50, 75, 90, 100)
MATERIAL_TOL = 1e-10  # Roundoff allowance in catalog mass units.
FD_STEP = 1e-3  # Days.


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solves", type=int, default=TOTAL_CALLS,
                        help=f"total Lambert call allowance (default: {TOTAL_CALLS})")
    args = parser.parse_args(argv)
    if not RESERVED_CALLS + 2 <= args.solves <= MAX_SOLVES:
        parser.error(f"--solves must be between {RESERVED_CALLS + 2} and {MAX_SOLVES}")
    return args


def search_allowances(total):
    available = total - RESERVED_CALLS
    return available // 2, available - available // 2


def replay(engine, initial, ids, arrivals, stays, burns):
    """Use the existing mission transition and retain pre-refuel fuel diagnostics."""
    states, landing = [initial], []
    for target, arrival, stay, burn in zip(ids, arrivals, stays, burns, strict=True):
        parent = states[-1]
        child = engine.apply_candidate(parent, candidate(engine.udp, target, arrival, burn), stay)
        if child is None:
            return None
        states.append(child)
        landing.append(parent.remaining_dv - burn)
    return states, landing


def preserves(state, totals, floor):
    return (state.remaining_dv >= floor
            and all(actual >= target - MATERIAL_TOL
                    for actual, target in zip(state.collected_materials, totals, strict=True)))


def validate(engine, initial, ids, schedule, totals, floor):
    arrivals, stays = schedule
    burns = [
        engine.calculate_transfer_dv(source, target, departure, arrival)
        for source, target, departure, arrival in zip(
            (initial.current_id, *ids[:-1]), ids,
            [initial.current_day, *(a + m for a, m in zip(arrivals[:-1], stays[:-1]))],
            arrivals, strict=True,
        )
    ]
    result = replay(engine, initial, ids, arrivals, stays, burns)
    if result is None or not preserves(result[0][-1], totals, floor):
        raise ValueError("Fresh replay violated route, material or fuel constraints.")
    score = engine.validate_route(result[0][-1], require_full_route=True)
    states, landing = result
    return states, landing, score


def schedule_of(states):
    stops = states[-1].route[1:]
    return [stop.arrival_day for stop in stops], [stop.mining_days for stop in stops]


class TimingProblem:
    """Optimize epochs with per-stop extraction and post-stop fuel as witnesses."""

    def __init__(self, np, engine, seed, totals, floor):
        self.np, self.engine, self.initial, self.totals, self.floor = np, engine, seed[0], totals, floor
        self.ids = [state.current_id for state in seed[1:]]
        self.n = n = len(self.ids)
        kinds = np.asarray([engine.udp.asteroid_materials_types[i] for i in self.ids])
        self.mass = np.asarray([engine.udp.asteroid_masses[i] for i in self.ids])
        self.is_fuel = kinds == 3
        self.ore = np.asarray([kinds == k for k in range(3)], dtype=float)
        self.best = schedule_of(seed)
        self.finish = seed[-1].current_day
        self.best_fuel = seed[-1].remaining_dv
        self.best_landing = None
        self.improvements = 0
        self.rejected = None
        self.rejected_finish = math.inf
        arrivals, stays = self.best
        self.x0 = np.r_[arrivals, stays, np.minimum(self.mass, np.asarray(stays) / 30),
                        [state.remaining_dv / TANK for state in seed[1:]]]
        self.bounds = ([(0, MISSION_END)] * n + [(1, 60)] * n
                       + [(0, mass) for mass in self.mass]
                       + [(0, 1)] * (n - 1) + [(floor / TANK, 1)])
        self.last_violation = None
        self.burn = lru_cache(maxsize=MAX_SOLVES)(self._burn)

    def _burn(self, leg, departure, arrival):
        source = (self.initial.current_id if leg == 0 else self.ids[leg - 1])
        # Keep speculative solver evaluations away from singular flight times.
        return self.engine.calculate_transfer_dv(source, self.ids[leg], departure,
                                                 max(arrival, departure + 0.05))

    def epochs(self, x):
        n = self.n
        return self.np.r_[self.initial.current_day, x[:n - 1] + x[n:2*n - 1]], x[:n]

    def margins(self, x):
        np, n = self.np, self.n
        departure, arrival = self.epochs(x)
        _, stay, extracted, fuel = x.reshape(4, n)
        burns = np.asarray([self.burn(i, d, a) for i, (d, a) in enumerate(zip(departure, arrival))])
        landing = np.r_[1.0, fuel[:-1]] - burns / TANK
        time = MISSION_END - arrival[-1] - stay[-1]
        flight = arrival - departure - 0.1
        ore = self.ore @ extracted - self.totals
        capacity = landing + self.is_fuel * extracted - fuel
        mining = stay / 30 - extracted
        margins = np.r_[flight, time, mining, ore, landing, capacity]
        groups = {"flight_days": flight, "deadline_days": [time],
                  "arrival_bounds_days": np.r_[arrival, MISSION_END - arrival], "extraction_mass": mining,
                  "material_mass": ore, "landing_mps": landing * TANK,
                  "fuel_balance_mps": capacity * TANK, "duration_days": np.r_[stay - 1, 60 - stay],
                  "deposit_mass": np.r_[extracted, self.mass - extracted],
                  "tank_mps": np.r_[fuel, 1 - fuel] * TANK,
                  "terminal_floor_mps": [fuel[-1] * TANK - self.floor]}
        self.last_violation = {key: max(0.0, -float(np.min(values))) for key, values in groups.items()}
        finish = arrival[-1] + stay[-1]
        if finish < self.finish:
            trial = (replay(self.engine, self.initial, self.ids, arrival, stay, burns)
                     if time >= 0 and np.min(flight) >= 0 else None)
            if trial is not None and preserves(trial[0][-1], self.totals, self.floor):
                self.best = arrival.copy(), stay.copy()
                self.finish = trial[0][-1].current_day
                self.best_fuel = trial[0][-1].remaining_dv
                self.best_landing = min(trial[1])
                self.improvements += 1
            elif finish < self.rejected_finish:
                self.rejected = arrival.copy(), stay.copy()
                self.rejected_finish = finish
        return margins

    def jacobian(self, x):
        """Differentiate each burn only in its two endpoint epochs."""
        np, n = self.np, self.n
        departure, arrival = self.epochs(x)
        jac = np.zeros((4*n + 4, 4*n))
        jac[n, [n - 1, 2*n - 1]] = -1
        jac[2*n + 1:2*n + 4, 2*n:3*n] = self.ore
        for i, (d, a) in enumerate(zip(departure, arrival)):
            jac[i, i] = 1
            jac[n + 1 + i, [n + i, 2*n + i]] = [1 / 30, -1]
            landing, balance = 2*n + 4 + i, 3*n + 4 + i
            base = self.burn(i, d, a)
            jac[[landing, balance], i] = (base - self.burn(i, d, a + FD_STEP)) / (FD_STEP * TANK)
            if i:
                jac[i, [i - 1, n + i - 1]] = -1
                rate = (base - self.burn(i, d + FD_STEP, a)) / (FD_STEP * TANK)
                jac[landing, [i - 1, n + i - 1, 3*n + i - 1]] = [rate, rate, 1]
                jac[balance] = jac[landing]
            jac[balance, [2*n + i, 3*n + i]] = [self.is_fuel[i], -1]
        return jac


def optimize(np, minimize, engine, seed, totals, floor, budget, allowance, *,
             label, baseline_day, seed_landing):
    problem = TimingProblem(np, engine, seed, totals, floor)
    problem.best_landing = min(seed_landing)
    objective = np.zeros(4 * problem.n)
    objective[[problem.n - 1, 2 * problem.n - 1]] = 1
    initial_calls = budget.solves
    budget.solve_limit = initial_calls + allowance
    counts = dict(iterations=0, jacobians=0, constraints=0)
    pending = list(CHECKPOINTS)

    def progress():
        used = budget.solves - initial_calls
        while pending and 100 * used >= pending[0] * allowance:
            percent = pending.pop(0)
            print(f"{label} {percent}% checkpoint | calls {used}/{allowance} | "
                  f"best exact-feasible finish {problem.finish:.8f} | "
                  f"days recovered {baseline_day - problem.finish:.8f} | "
                  f"min landing fuel {problem.best_landing:.6f} m/s | "
                  f"terminal fuel {problem.best_fuel:.6f} m/s")

    def constraints(x):
        counts["constraints"] += 1
        result = problem.margins(x)
        progress()
        return result

    def jacobian(x):
        result = problem.jacobian(x)
        counts["jacobians"] += 1
        progress()
        return result

    def major_iteration(_):
        counts["iterations"] += 1

    try:
        result = minimize(lambda x: objective @ x, problem.x0, jac=lambda _: objective,
                          bounds=problem.bounds, method="SLSQP",
                          constraints={"type": "ineq", "fun": constraints, "jac": jacobian},
                          callback=major_iteration,
                          options={"ftol": 1e-9, "maxiter": 100})
        reason = ("convergence" if result.success else
                  "iteration limit" if result.status == 9 else "other solver condition")
        reason += f" (status={result.status}: {result.message})"
        try:
            constraints(result.x)
        except SearchLimit:
            reason += "; final solver-point check hit the Lambert allowance"
    except SearchLimit:
        reason = "Lambert search allowance exhausted"
    except RuntimeError as error:
        reason = f"solver evaluation stopped: {error}"
    progress()
    if pending:
        print(f"{label} checkpoints unreached: {', '.join(f'{p}%' for p in pending)}")
    counts.update(lambert_calls=budget.solves - initial_calls,
                  cache_hits=problem.burn.cache_info().hits, improvements=problem.improvements)
    return problem, reason, counts


def diagnose_rejected(problem, budget, total):
    """Replay the earliest rejected timing with uncached exact transfers."""
    budget.solve_limit = min(total - REPLAY_AND_VALIDATE, budget.solves + LEGS)
    if problem.rejected is None:
        return "no earlier-finishing rejected timing was evaluated"
    parent, engine = problem.initial, problem.engine
    for target, arrival, stay in zip(problem.ids, *problem.rejected, strict=True):
        leg = f"asteroid {target} on day {arrival:.8f}"
        if not math.isfinite(arrival) or arrival - parent.current_day < 0.1:
            return f"{leg}: flight time below 0.1 day or nonfinite arrival"
        if not 1 <= stay <= 60 or arrival + stay > MISSION_END:
            return f"{leg}: mining duration or completion deadline violation"
        try:
            burn = engine.calculate_transfer_dv(parent.current_id, target, parent.current_day, arrival)
        except (RuntimeError, ValueError) as error:
            return f"{leg}: exact Lambert evaluation stopped ({error})"
        if not math.isfinite(burn) or burn < 0:
            return f"{leg}: invalid exact Lambert Δv {burn}"
        if burn > parent.remaining_dv:
            return f"{leg}: landing fuel shortfall {burn - parent.remaining_dv:.9f} m/s"
        parent = engine.apply_candidate(parent, candidate(engine.udp, target, arrival, burn), stay)
        if parent is None:
            return f"{leg}: rejected by route transition"
    deficits = [f"{name} {target - actual:.12g}" for name, actual, target in zip(
        ("gold", "platinum", "nickel"), parent.collected_materials, problem.totals, strict=True,
    ) if actual < target - MATERIAL_TOL]
    if deficits:
        return f"material shortfall: {', '.join(deficits)}"
    if parent.remaining_dv < problem.floor:
        return f"terminal fuel floor shortfall {problem.floor - parent.remaining_dv:.9f} m/s"
    return "fresh replay found no physical, material or terminal fuel violation"


def report(label, result, baseline, engine, elapsed, calls):
    states, landing, score = result
    previous, initial_landing, _ = baseline
    final = states[-1]
    low = min(range(len(landing)), key=landing.__getitem__)
    print(f"{label} independently ESA-validated | finish {previous[-1].current_day:.8f} -> "
          f"{final.current_day:.8f} | days recovered {previous[-1].current_day - final.current_day:.8f}")
    print(f"  Materials {final.collected_materials} | official score {score!r} | "
          f"min landing fuel {landing[low]:.6f} m/s at {states[low + 1].current_id} | "
          f"terminal fuel {final.remaining_dv:.6f} m/s | Lambert calls {calls} | runtime {elapsed:.3f} s")
    for i, (before, after) in enumerate(zip(previous[1:], states[1:])):
        if engine.udp.asteroid_materials_types[after.current_id] == 3:
            arrival = after.route[-1].arrival_day - before.route[-1].arrival_day
            print(f"  Refuel {after.current_id} | arrival {arrival:+.6f} d | "
                  f"departure {after.current_day - before.current_day:+.6f} d | "
                  f"landing fuel {landing[i] - initial_landing[i]:+.6f} m/s | "
                  f"departure fuel {after.remaining_dv - before.remaining_dv:+.6f} m/s")


def main(argv=None):
    total = parse_args(argv).solves
    search_b, search_c = search_allowances(total)
    started = perf_counter()
    import numpy as np
    from scipy.optimize import minimize
    from algorithms import beam_search as engine

    saved = json.loads(SOURCE.read_text(encoding="utf-8"))
    if (len(saved["visited_asteroids"]) != LEGS + 1 or saved["official_score"] != PROTECTED_SCORE
            or (saved["arrival_times"][0], saved["mining_times"][0]) != (0, 1)):
        raise ValueError("Unexpected protected itinerary.")
    ids = saved["visited_asteroids"][1:]
    totals = tuple(saved["collected_materials"][str(k)] for k in range(3))
    budget = Budget(engine.pk.lambert_problem, math.inf)
    budget.solve_limit = BASELINE_CALLS
    print(f"Lambert budget {total}: baseline {BASELINE_CALLS}, A validation {REPLAY_AND_VALIDATE}, "
          f"B search {search_b}, C search {search_c}, B/C diagnostics {2 * LEGS}, "
          f"B/C validation {2 * REPLAY_AND_VALIDATE}")
    with patch.object(engine.pk, "lambert_problem", budget):
        reconstructed = engine.load_and_replay_baseline(SOURCE)
        initial = reconstructed[0]
        baseline = validate(engine, initial, ids, schedule_of(reconstructed), totals, 0)
        check_result(saved, baseline[0][-1], baseline[2])
        report("Baseline", baseline, baseline, engine, perf_counter() - started, budget.solves)
        floor = baseline[0][-1].remaining_dv
        phase_start, before = perf_counter(), budget.solves
        arrivals, stays = schedule_of(baseline[0])
        stays[-1] = max(1, min(stays[-1], 30 * engine.udp.asteroid_masses[ids[-1]]))
        budget.solve_limit = before + REPLAY_AND_VALIDATE
        control = validate(engine, initial, ids, (arrivals, stays), totals, floor)
        report("A fixed transfers", control, baseline, engine, perf_counter() - phase_start,
               budget.solves - before)
        seed = control
        for label, terminal_floor, allowance in (("B", floor, search_b), ("C", 0, search_c)):
            phase_start, before = perf_counter(), budget.solves
            problem, reason, counts = optimize(
                np, minimize, engine, seed[0], totals, terminal_floor, budget, allowance,
                label=label, baseline_day=baseline[0][-1].current_day, seed_landing=seed[1],
            )
            print(f"{label} solver: {reason} | last completed evaluation violations {problem.last_violation}")
            print(f"{label} search | major iterations {counts['iterations']} | "
                  f"completed Jacobians {counts['jacobians']} | constraint evaluations {counts['constraints']} | "
                  f"Lambert calls {counts['lambert_calls']} | cache hits {counts['cache_hits']} | "
                  f"accepted feasible improvements {counts['improvements']}")
            diagnostic_start = budget.solves
            diagnosis = diagnose_rejected(problem, budget, total)
            rejected = (f"finish {problem.rejected_finish:.8f} | " if problem.rejected is not None else "")
            print(f"{label} diagnostic | {rejected}{diagnosis} | "
                  f"Lambert calls {budget.solves - diagnostic_start}")
            validation_start = budget.solves
            budget.solve_limit = min(total, validation_start + REPLAY_AND_VALIDATE)
            try:
                verified = validate(engine, initial, ids, problem.best, totals, terminal_floor)
            except (ValueError, RuntimeError) as error:
                print(f"{label} candidate failed independent validation ({error}); "
                      f"retaining previously verified schedule | Lambert calls {budget.solves - before} "
                      f"({budget.solves - validation_start} validation) | "
                      f"runtime {perf_counter() - phase_start:.3f} s")
                continue
            seed = verified
            print(f"{label} validation Lambert calls {budget.solves - validation_start}")
            report(label, verified, baseline, engine, perf_counter() - phase_start, budget.solves - before)
    print(f"Total Lambert calls {budget.solves}/{total} | runtime {perf_counter() - started:.3f} s")


if __name__ == "__main__":
    main()
