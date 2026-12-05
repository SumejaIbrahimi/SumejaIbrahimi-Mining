"""Measure recoverable mission time on the fixed, protected asteroid sequence."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from experiments.terminal_nickel_timing import MISSION_END, PROTECTED_SCORE, SOURCE
from experiments.early_gold_experiment import export_result
from optimization.four_stop_suffix_search import (
    MAX_SOLVES, Budget, SearchLimit, TANK, candidate, check_result,
)


LEGS = 43
TOTAL_CALLS = 5000
REPLAY_AND_VALIDATE = 3 * LEGS
BASELINE_CALLS = 4 * LEGS
RESERVED_CALLS = BASELINE_CALLS + 3 * REPLAY_AND_VALIDATE + 2 * LEGS
CHECKPOINTS = (10, 25, 50, 75, 90, 100)
REPAIR_CALLS = 1000
REPAIR_OFFSETS = (-0.5, -0.25, -0.05, -0.01, 0, 0.01, 0.05, 0.25, 0.5)
MATERIAL_TOL = 1e-10  # Roundoff allowance in catalog mass units.
FD_STEP = 1e-3  # Days.


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solves", type=int, default=TOTAL_CALLS,
                        help=f"total Lambert call allowance (default: {TOTAL_CALLS})")
    parser.add_argument("--repair", action="store_true",
                        help="allow up to 1000 additional Lambert calls for feasibility repair")
    parser.add_argument("--export-prefix", type=Path,
                        help="create PREFIX-B.json and PREFIX-C.json for verified repairs")
    args = parser.parse_args(argv)
    if args.export_prefix is not None and not args.repair:
        parser.error("--export-prefix requires --repair")
    maximum = MAX_SOLVES - (REPAIR_CALLS if args.repair else 0)
    if not RESERVED_CALLS + 2 <= args.solves <= maximum:
        parser.error(f"--solves must be between {RESERVED_CALLS + 2} and {maximum}")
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


def replay_schedule(engine, initial, ids, schedule, transfer):
    arrivals, stays = schedule
    departures = [initial.current_day, *(a + m for a, m in zip(arrivals[:-1], stays[:-1]))]
    burns = [
        transfer(source, target, departure, arrival)
        for source, target, departure, arrival in zip(
            (initial.current_id, *ids[:-1]), ids, departures, arrivals, strict=True,
        )
    ]
    return replay(engine, initial, ids, arrivals, stays, burns)


def validate(engine, initial, ids, schedule, totals, floor):
    result = replay_schedule(engine, initial, ids, schedule, engine.calculate_transfer_dv)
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


def find_c_repair(engine, initial, ids, schedule, totals, anchor):
    """Screen schedules using exact transfers, reusing burns at unchanged epochs."""
    transfer = lru_cache(maxsize=REPAIR_CALLS)(engine.calculate_transfer_dv)
    best, method, finish = None, None, anchor[0][-1].current_day

    def screen(targets, arrivals, stays):
        departure = initial.current_day
        for arrival, stay in zip(arrivals, stays, strict=True):
            if not (arrival - departure >= 0.1 and 1 <= stay <= 60
                    and arrival + stay <= MISSION_END):
                return None
            departure = arrival + stay
        try:
            return replay_schedule(engine, initial, targets, (arrivals, stays), transfer)
        except SearchLimit:
            raise
        except (ValueError, RuntimeError):
            return None

    def probe(arrivals, stays, label):
        nonlocal best, method, finish
        trial = screen(ids, arrivals, stays)
        if trial is None or not preserves(trial[0][-1], totals, 0):
            return False
        if trial[0][-1].current_day < finish:
            best, method, finish = (list(arrivals), list(stays)), label, trial[0][-1].current_day
        return True

    arrivals, stays = map(list, schedule)
    try:
        dates = [arrivals[-1] + offset for offset in REPAIR_OFFSETS]
        feasible = [probe([*arrivals[:-1], day], stays, "final arrival") for day in dates]
        if any(feasible):
            first = feasible.index(True)
            if first:
                lo, hi = dates[first - 1:first + 1]
                for _ in range(6):
                    mid = (lo + hi) / 2
                    if probe([*arrivals[:-1], mid], stays, "final arrival refinement"):
                        hi = mid
                    else:
                        lo = mid
        if best is None and 6459 in ids:
            i = ids.index(6459)
            prefix = screen(ids[:i + 1], arrivals[:i + 1], stays[:i + 1])
            if prefix is not None:
                mass = engine.udp.asteroid_masses[6459]
                extracted = min(mass, stays[i] / 30)
                deposit_left = mass - extracted
                headroom = TANK - prefix[0][-1].remaining_dv
                print(f"C repair refuel 6459 | deposit left {deposit_left:.9f} | "
                      f"tank headroom {headroom:.6f} m/s")
                extra = 30 * min(deposit_left, headroom / TANK)
                adjustments = [-0.5, -0.25, -0.05, -0.01]
                if extra > 0:
                    adjustments.extend(sorted({min(extra, step) for step in (0.01, 0.05, 0.25, 0.5)}))
                for delta in adjustments:
                    trial_stays = stays.copy()
                    trial_stays[i] += delta
                    for day in dates:
                        probe([*arrivals[:-1], day], trial_stays, "refuel stay and final arrival")
        if best is None:
            anchor_arrivals, anchor_stays = schedule_of(anchor[0])
            for weight in (0.99, 0.975, 0.95, 0.9, 0.8, 0.65, 0.5, 0.25):
                probe([a + weight * (b - a) for a, b in zip(anchor_arrivals, arrivals, strict=True)],
                      [a + weight * (b - a) for a, b in zip(anchor_stays, stays, strict=True)],
                      f"interpolation ({weight:g} toward rejected C)")
    except SearchLimit:
        print("C repair search reached its Lambert allowance")
    return best, method


def repair_rejections(engine, baseline, anchor, ids, totals, rejected, budget):
    started, before = perf_counter(), budget.solves
    initial = baseline[0][0]
    print(f"Repair budget {REPAIR_CALLS}: B validation {REPLAY_AND_VALIDATE}, "
          f"C screening {REPAIR_CALLS - 2 * REPLAY_AND_VALIDATE}, C validation {REPLAY_AND_VALIDATE}")

    def verify(method, schedule, phase_started, phase_before):
        budget.solve_limit = budget.solves + REPLAY_AND_VALIDATE
        try:
            result = validate(engine, initial, ids, schedule, totals, 0)
        except (ValueError, RuntimeError) as error:
            print(f"{method} failed: {error} | Lambert calls {budget.solves - phase_before} | "
                  f"runtime {perf_counter() - phase_started:.3f} s")
            return None
        report(f"{method} succeeded", result, baseline, engine,
               perf_counter() - phase_started, budget.solves - phase_before)
        return result

    verified = {}
    if rejected.get("B") is not None:
        result = verify("B repair (unchanged schedule, terminal floor removed)",
                        rejected["B"], started, before)
        if result is not None:
            verified["B"] = result
            if result[0][-1].current_day < anchor[0][-1].current_day:
                anchor = result
    else:
        print("B repair skipped: no rejected schedule")

    if rejected.get("C") is not None:
        phase_started, phase_before = perf_counter(), budget.solves
        budget.solve_limit = phase_before + REPAIR_CALLS - 2 * REPLAY_AND_VALIDATE
        schedule, method = find_c_repair(engine, initial, ids, rejected["C"], totals, anchor)
        if schedule is not None:
            result = verify(f"C repair ({method})", schedule, phase_started, phase_before)
            if result is not None:
                verified["C"] = result
        else:
            print(f"C repair failed: no feasible schedule improved the verified anchor | "
                  f"Lambert calls {budget.solves - phase_before} | runtime {perf_counter() - phase_started:.3f} s")
    else:
        print("C repair skipped: no rejected schedule")
    print(f"Repair total Lambert calls {budget.solves - before}/{REPAIR_CALLS} | "
          f"runtime {perf_counter() - started:.3f} s")
    return verified


def main(argv=None):
    args = parse_args(argv)
    total = args.solves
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
    repairs = {}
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
        rejected_schedules = {}
        for label, terminal_floor, allowance in (("B", floor, search_b), ("C", 0, search_c)):
            phase_start, before = perf_counter(), budget.solves
            problem, reason, counts = optimize(
                np, minimize, engine, seed[0], totals, terminal_floor, budget, allowance,
                label=label, baseline_day=baseline[0][-1].current_day, seed_landing=seed[1],
            )
            if args.repair:
                rejected_schedules[label] = problem.rejected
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
        if args.repair:
            repairs = repair_rejections(engine, baseline, seed, ids, totals, rejected_schedules, budget)
            total += REPAIR_CALLS
    print(f"Total Lambert calls {budget.solves}/{total} | runtime {perf_counter() - started:.3f} s")
    if args.export_prefix is not None:
        for label, (states, _, score) in repairs.items():
            output = Path(f"{args.export_prefix}-{label}.json")
            export_result(states[-1], score, output=output, algorithm=f"Verified continuous repair {label}")
            print(f"Saved {output}")
    return repairs


if __name__ == "__main__":
    main()
