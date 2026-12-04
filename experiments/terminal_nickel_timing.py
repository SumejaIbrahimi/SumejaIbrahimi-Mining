"""Compare two timing grids for replacing the protected route's last stop."""

import math
from time import perf_counter
from unittest.mock import patch

from core.paths import RESULTS_DIR
from optimization.four_stop_suffix_search import Budget, candidate


SOURCE = RESULTS_DIR / "joint_fuel_platinum_nickel_best_result.json"
PROTECTED_SCORE = 8.86700662229325
PROTECTED_DEPOSIT = 0.747375717762332
MISSION_END = 1827
SHORTLIST_SIZE = 12
ARRIVAL_RADIUS = 4
NICKEL = 2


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


def shortlist(engine, incumbent, prefix, center):
    """Rank richer nickel by same-epoch orbital proximity before exact solves."""
    udp = engine.udp
    epoch = engine.esa["T_START"].mjd2000 + center
    flight_seconds = (center - prefix.current_day) * engine.pk.DAY2SEC
    source_position, source_velocity = udp.asteroids[prefix.current_id].eph(epoch)
    ranked = []
    for target, (kind, mass) in enumerate(zip(udp.asteroid_materials_types, udp.asteroid_masses)):
        if kind != NICKEL or mass <= PROTECTED_DEPOSIT or target in incumbent.visited_asteroids:
            continue
        position, velocity = udp.asteroids[target].eph(epoch)
        geometry = (math.dist(source_position, position) / flight_seconds
                    + math.dist(source_velocity, velocity))
        ranked.append((geometry, target))
    return [target for _, target in sorted(ranked)[:SHORTLIST_SIZE]]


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


def main():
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
