"""Run the terminal nickel control or a bounded continuous platinum–nickel search."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from core.paths import RESULTS_DIR
from optimization.four_stop_suffix_search import MAX_SOLVES, Budget, SearchLimit, candidate, check_result


SOURCE = RESULTS_DIR / "joint_fuel_platinum_nickel_best_result.json"
PROTECTED_SCORE = 8.86700662229325
PROTECTED_DEPOSIT = 0.747375717762332
MISSION_END = 1827
SHORTLIST_SIZE = 12
ARRIVAL_RADIUS = 4
NICKEL = 2
PLATINUM = 1
PAIR_TARGET = 9.000001
PAIR_BUDGET = 20000
PAIR_FINALISTS = 3


def arrival_grid(earliest, latest, ticks_per_day):
    return (tick / ticks_per_day for tick in
            range(earliest * ticks_per_day, latest * ticks_per_day + 1))


def terminal_stay(arrival, mass, ticks_per_day):
    """Use the shortest grid stay that exhausts the deposit if time permits."""
    available = min(60, MISSION_END - arrival)
    if available < 1:
        return None
    full_ticks = max(ticks_per_day, math.ceil(30 * mass * ticks_per_day))
    return min(available, full_ticks / ticks_per_day)


def shortlist(engine, incumbent, prefix, center, *, kind=NICKEL, minimum=PROTECTED_DEPOSIT,
              target_mass=None):
    """Rank eligible deposits by orbital proximity before exact solves."""
    udp = engine.udp
    epoch = engine.esa["T_START"].mjd2000 + center
    flight_seconds = (center - prefix.current_day) * engine.pk.DAY2SEC
    source_position, source_velocity = udp.asteroids[prefix.current_id].eph(epoch)
    ranked = []
    for target, (material, mass) in enumerate(zip(udp.asteroid_materials_types, udp.asteroid_masses)):
        if material != kind or mass <= minimum or target in incumbent.visited_asteroids:
            continue
        position, velocity = udp.asteroids[target].eph(epoch)
        geometry = (math.dist(source_position, position) / flight_seconds
                    + math.dist(source_velocity, velocity))
        ranked.append((geometry, target, mass))
    ranked.sort()
    if target_mass is None:
        return [target for _, target, _ in ranked[:SHORTLIST_SIZE]]
    preferred = [target for _, target, mass in ranked if mass >= target_mass][:16]
    selected = set(preferred)
    return preferred + [target for _, target, _ in ranked if target not in selected][:20 - len(preferred)]


def best_trial(engine, prefix, targets, earliest, latest, ticks_per_day):
    best = None
    for arrival in arrival_grid(earliest, latest, ticks_per_day):
        for target in targets:
            stay = terminal_stay(arrival, engine.udp.asteroid_masses[target], ticks_per_day)
            if stay is None:
                continue
            dv = engine.calculate_transfer_dv(prefix.current_id, target, prefix.current_day, arrival)
            state = engine.apply_candidate(prefix, candidate(engine.udp, target, arrival, dv), stay)
            if state is not None and (
                best is None or (min(state.collected_materials), state.remaining_dv)
                > (min(best.collected_materials), best.remaining_dv)
            ):
                best = state
    return best


def compare_grid(engine, budget, prefix, targets, window, ticks_per_day):
    started, initial_solves = perf_counter(), budget.solves
    best = best_trial(engine, prefix, targets, *window, ticks_per_day)
    search_solves = budget.solves - initial_solves
    score = None if best is None else engine.validate_route(best, require_full_route=True)
    print(f"{1 / ticks_per_day:g}-day grid | Lambert calls {budget.solves - initial_solves} "
          f"({search_solves} search) | runtime {perf_counter() - started:.3f} s")
    if best is None:
        print("  No feasible replacement. Best official score unavailable.")
        return None
    stop = best.route[-1]
    print(f"  Asteroid {stop.asteroid_id} | arrival {stop.arrival_day:g} | "
          f"mining {stop.mining_days:g} days | finish {best.current_day:g}")
    print(f"  Official score {score!r} | change vs protected {score - PROTECTED_SCORE:+.12f} | "
          f"materials (gold, platinum, nickel) {best.collected_materials} | "
          f"final fuel {best.remaining_dv:.6f} m/s")
    return score


def diverse_platinum(states):
    """Keep early, high-fuel and high-yield departures across asteroid/day bins."""
    orders = (sorted(states, key=lambda s: (s.current_day, -s.remaining_dv)),
              sorted(states, key=lambda s: (-s.remaining_dv, s.current_day)),
              sorted(states, key=lambda s: (-s.collected_materials[PLATINUM], s.current_day)))
    selected = {}
    for group in zip(*orders):
        for state in group:
            selected.setdefault((state.current_id, math.floor(state.current_day)), state)
        if len(selected) >= 24:
            break
    return list(selected.values())[:24]


def pair_trials(engine, prefix, incumbent, counts, tested):
    """Yield complete, exact-transfer trials. The caller owns the Lambert cutoff."""
    required = [PAIR_TARGET - prefix.collected_materials[k] for k in (PLATINUM, NICKEL)]
    minimum = [min(incumbent.collected_materials) - prefix.collected_materials[k]
               for k in (PLATINUM, NICKEL)]
    pt_center, ni_center = [stop.arrival_day for stop in incumbent.route[-2:]]

    def probe(parent, target, arrival, stays, terminal_reserve):
        kind = int(engine.udp.asteroid_materials_types[target])
        counts["platinum trials" if kind == PLATINUM else "nickel trials"] += 1
        tested[kind].add(target)
        stays = [stay for stay in stays if arrival + stay + terminal_reserve <= MISSION_END]
        if not stays:
            counts["deadline rejections"] += 1
            return
        if arrival - parent.current_day < 0.1:
            counts["flight-time rejections"] += 1
            return
        try:
            dv = engine.calculate_transfer_dv(parent.current_id, target, parent.current_day, arrival)
        except SearchLimit:
            raise
        except (ValueError, RuntimeError):
            counts["Lambert failures"] += 1
            return
        if math.isfinite(dv) and dv > parent.remaining_dv:
            counts["fuel rejections"] += 1
            return
        for stay in stays:
            state = engine.apply_candidate(parent, candidate(engine.udp, target, arrival, dv), stay)
            if state is not None:
                yield state

    platinum = shortlist(engine, incumbent, prefix, pt_center, kind=PLATINUM,
                         minimum=minimum[0] - 1e-10, target_mass=required[0])
    states = []
    for target in platinum:
        full = 30 * engine.udp.asteroid_masses[target]
        stays = sorted({max(1, min(full, days)) for days in (30 * minimum[0], 30 * required[0], full)})
        for tick in range(-12, 13):
            states.extend(probe(prefix, target, pt_center + tick / 2, stays,
                                0.1 + max(1, 30 * (minimum[1] - 1e-10))))
    parents = diverse_platinum(states)
    counts["Platinum departures retained"] = len(parents)
    for parent in parents:
        earliest = math.nextafter(parent.current_day + 0.1, math.inf)
        center = max(ni_center, earliest)
        nickel = shortlist(engine, incumbent, parent, center, kind=NICKEL,
                           minimum=minimum[1] - 1e-10, target_mass=required[1])
        latest_target = MISSION_END - max(1, 30 * required[1])
        dates = sorted({center + tick / 2 for tick in range(-16, 17)} | {latest_target, earliest})
        for target in nickel:
            full = max(1, 30 * engine.udp.asteroid_masses[target])
            for arrival in dates:
                stay = min(full, MISSION_END - arrival)
                if stay < max(1, 30 * (minimum[1] - 1e-10)):
                    tested[NICKEL].add(target)
                    counts["nickel trials"] += 1
                    counts["deadline rejections"] += 1
                    continue
                yield from probe(parent, target, arrival, [stay], 0)


def run_pair(source, solves):
    from algorithms import beam_search as engine
    from experiments.whole_route_timing import REPLAY_AND_VALIDATE, report, schedule_of, validate

    started = perf_counter()
    saved = json.loads(source.read_text(encoding="utf-8"))
    protected = json.loads(SOURCE.read_text(encoding="utf-8"))
    ids = saved["visited_asteroids"]
    if (ids != protected["visited_asteroids"] or ids[-3:] != [6459, 1033, 6791]
            or saved.get("algorithm") != "Verified continuous repair B"):
        raise ValueError("Expected the verified continuous repair B export on the protected sequence.")
    totals = tuple(protected["collected_materials"][str(k)] for k in range(3))
    budget = Budget(engine.pk.lambert_problem, math.inf)
    counts, tested = Counter(), {PLATINUM: set(), NICKEL: set()}
    rank = lambda state: (min(state.collected_materials), state.remaining_dv, -state.current_day)
    with patch.object(engine.pk, "lambert_problem", budget):
        states = engine.load_and_replay_baseline(source)
        baseline = validate(engine, states[0], ids[1:], schedule_of(states), totals, 0)
        check_result(saved, baseline[0][-1], baseline[2])
        prefix, incumbent = baseline[0][-3], baseline[0][-1]
        floors = (incumbent.collected_materials[0], baseline[2], baseline[2])
        print(f"B score {baseline[2]!r} | required yields for {PAIR_TARGET:.6f} goal "
              f"(platinum, nickel): {tuple(PAIR_TARGET - prefix.collected_materials[k] for k in (1, 2))}")
        finalists = []
        budget.solve_limit = solves - PAIR_FINALISTS * REPLAY_AND_VALIDATE
        try:
            for state in pair_trials(engine, prefix, incumbent, counts, tested):
                if all(new >= old - 1e-10 for new, old in
                       zip(state.collected_materials, floors)):
                    finalists.append(state)
                    finalists = sorted(finalists, key=rank, reverse=True)[:PAIR_FINALISTS]
        except SearchLimit:
            print("Pair search reached the Lambert allowance reserved for screening")
        budget.solve_limit = solves
        verified = []
        for state in finalists:
            stops = state.route[1:]
            route_ids = [stop.asteroid_id for stop in stops]
            schedule = [stop.arrival_day for stop in stops], [stop.mining_days for stop in stops]
            try:
                result = validate(engine, states[0], route_ids, schedule, floors, 0)
            except (ValueError, RuntimeError) as error:
                print(f"Pair finalist failed independent validation: {error}")
                continue
            verified.append(result)
    best = max(verified, key=lambda result: result[2], default=baseline)
    stats = ", ".join(f"{key}: {counts[key]}" for key in (
        "platinum trials", "nickel trials", "Platinum departures retained", "fuel rejections",
        "deadline rejections", "flight-time rejections", "Lambert failures",
    ))
    print(f"Distinct candidates tested | platinum {len(tested[PLATINUM])} | nickel {len(tested[NICKEL])}")
    print(stats)
    gold, platinum, nickel = best[0][-1].collected_materials
    if best[2] > 9:
        print("Target met: verified score strictly above 9")
    else:
        limits = [name for name, value in zip(("gold", "platinum", "nickel"), (gold, platinum, nickel))
                  if value <= 9]
        print(f"Target missed | best verified change vs B {best[2] - baseline[2]:+.12f} | "
              f"limiting materials: {', '.join(limits)} | verified replacement finalists {len(verified)}")
    print(f"Selected platinum/nickel IDs: {[stop.asteroid_id for stop in best[0][-1].route[-2:]]}")
    report("Best verified itinerary", best, baseline, engine, perf_counter() - started, budget.solves)
    print(f"Total Lambert calls {budget.solves}/{solves}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, metavar="REPAIR_B_JSON",
                        help="search for a replacement pair using this verified B export")
    parser.add_argument("--solves", type=int, default=PAIR_BUDGET, help="hard Lambert call cap for --pair")
    args = parser.parse_args(argv)
    if args.pair is not None:
        if not 1000 <= args.solves <= MAX_SOLVES:
            parser.error(f"--solves must be between 1000 and {MAX_SOLVES}")
        return run_pair(args.pair, args.solves)
    started = perf_counter()
    from algorithms import beam_search as engine

    budget = Budget(engine.pk.lambert_problem, started + 60)
    with patch.object(engine.pk, "lambert_problem", budget):
        states = engine.load_and_replay_baseline(SOURCE)
        prefix, incumbent = states[-2:]
        if len(states) != 44 or incumbent.current_id != 6791:
            raise ValueError("Expected the 44-stop protected route ending at asteroid 6791.")
        score = engine.validate_route(incumbent, require_full_route=True)
        if not math.isclose(score, PROTECTED_SCORE, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Protected score mismatch: {score!r}")

        center = incumbent.route[-1].arrival_day
        window = (max(center - ARRIVAL_RADIUS, math.ceil(prefix.current_day + 0.1)),
                  min(center + ARRIVAL_RADIUS, MISSION_END - 1))
        targets = shortlist(engine, incumbent, prefix, center)
        print(f"Protected score {score!r} | prefix/validation Lambert calls {budget.solves}")
        print(f"Shared arrival window {window[0]}–{window[1]} | shortlist {targets}")
        integer = compare_grid(engine, budget, prefix, targets, window, 1)
        fractional = compare_grid(engine, budget, prefix, targets, window, 4)
        if integer is not None and fractional is not None:
            print(f"Fractional minus integer score: {fractional - integer:+.12f}")
    print(f"Total Lambert calls {budget.solves} | runtime {perf_counter() - started:.3f} s")


if __name__ == "__main__":
    main()
