"""Incumbent-seeded destroy and repair with exact downstream continuation."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
import json
import math
import random
import time

from core.paths import RESULTS_DIR
from experiments.early_gold_experiment import export_result
from optimization.four_stop_suffix_search import Budget, candidate, check_result, replay
from optimization.global_multistart_beam import (
    CatalogShortlist, EPHEMERIS_STEP, MAX_SOLVES, MISSION_END, SearchLimit, TANK,
    TIME_LIMIT, VALIDATION_SECONDS,
)
from optimization.pareto_tail_search import pareto_front
from optimization.six_stop_suffix_search import route_arrays


SOURCE = RESULTS_DIR / "joint_fuel_platinum_nickel_best_result.json"
OUTPUT = RESULTS_DIR / "large_neighborhood_best_result.json"
INCUMBENT_SCORE = 8.86700662229325
WINDOWS = ((7, 15), (19, 31), (31, 44))
FLIGHTS = (8, 14, 20, 28, 36, 52)
EPSILON = 1e-8
# Independent replay, validator replay and official fitness each solve every leg.
SOLVES_PER_VALIDATED_LEG = 3
INCUMBENT_LEGS = 43


@dataclass(frozen=True)
class Neighborhood:
    prefix_length: int
    removed: tuple
    rejoins: tuple


def neighborhood(route, first, last):
    """Convert inclusive one-based stop numbers into a prefix and suffixes."""
    if not 2 <= first <= last <= len(route):
        raise ValueError("Window must remove at least one stop after the start")
    if last == len(route):
        rejoins = ()
    else:
        # Rejoin at the original boundary or skip up to two more visits.
        rejoins = tuple(route[index:] for index in range(last, min(last + 3, len(route))))
    return Neighborhood(first - 1, route[first - 1:last], rejoins)


def rank(state):
    return min(state.collected_materials), sum(state.collected_materials), state.remaining_dv


def retain_complete(incumbent, states, size=8):
    """Keep the control, score leaders and routes that free different resources."""
    pool = sorted(dict.fromkeys(states), key=rank, reverse=True)
    pool = [state for state in pool if rank(state)[0] >= rank(incumbent)[0] - 0.35]
    selected = dict.fromkeys((incumbent, *pool[:2]))
    objectives = [
        *(lambda state, kind=kind: state.collected_materials[kind] for kind in range(3)),
        lambda state: -state.current_day,
        lambda state: state.remaining_dv,
    ]
    if pool:
        for objective in objectives:
            selected[max(pool, key=lambda state: (objective(state), rank(state)))] = None
    return list(dict.fromkeys((*selected, *pool)))[:size]


class CandidateLanes(CatalogShortlist):
    """Reuse coarse catalog ephemerides, keeping distinct reasons to probe an edge."""

    def lanes(self, state, arrival, preferred, excluded):
        np = self.np
        day = EPHEMERIS_STEP * round(arrival / EPHEMERIS_STEP)
        positions, velocities = self.ephemerides(day)
        seconds = (arrival - state.current_day) * 86400
        geometry = (
            np.linalg.norm(positions - positions[state.current_id], axis=1) / seconds
            + np.linalg.norm(velocities - velocities[state.current_id], axis=1)
        )
        available = state.visited_asteroids | excluded

        def top(group, cost, count):
            order = self.np.argsort(cost[group], kind="stable")
            eligible = (int(group[index]) for index in order if int(group[index]) not in available)
            return tuple(islice(eligible, count))

        # One cheap option per ore kind prevents Platinum and Nickel from
        # disappearing when the cheapest bodies happen to be mostly Gold.
        cheap = tuple(target for group in self.groups[:3] for target in top(group, geometry, 1))
        platinum = self.groups[1]
        platinum_cost = geometry / 3500 - 2 * self.masses
        rich = top(platinum[self.masses[platinum] >= 0.9], platinum_cost, 1)
        rich = tuple(dict.fromkeys((*rich, *top(platinum, platinum_cost, 2))))[:2]
        headroom = TANK - np.maximum(0, state.remaining_dv - geometry)
        net = np.minimum(self.masses * TANK, headroom) - geometry
        fuel = top(self.groups[3], -net, 2)
        controls = tuple(target for target in preferred if target not in available)
        return {"cheap": cheap, "platinum": rich, "fuel": fuel, "control": controls}


class RepairSearch:
    def __init__(self, engine, budget, shortlist, width, target=9.4):
        self.engine = engine
        self.budget = budget
        self.shortlist = shortlist
        self.width = width
        self.target = target
        self.stats = Counter()
        self.transfer = lru_cache(maxsize=MAX_SOLVES)(self._transfer)

    def _transfer(self, source, departure, target, arrival):
        try:
            return self.engine.calculate_transfer_dv(source, target, departure, arrival)
        except SearchLimit:
            raise
        except (ValueError, RuntimeError):
            return math.nan

    def option(self, parent, target, arrival):
        self.budget.check_time()
        if target in parent.visited_asteroids:
            self.stats["duplicate"] += 1
        elif not parent.current_day < arrival < MISSION_END:
            self.stats["flight or deadline"] += 1
        else:
            burn = self.transfer(parent.current_id, parent.current_day, target, arrival)
            if not math.isfinite(burn) or burn < 0:
                self.stats["invalid Lambert"] += 1
            elif burn > parent.remaining_dv:
                self.stats["insufficient fuel"] += 1
            else:
                return candidate(self.engine.udp, target, arrival, burn)
        return None

    def children(self, parent, option, reference_stay=None, *, continuation=False):
        latest = MISSION_END - option["arrival_day"]
        material = option["material"]
        full = max(1, math.ceil(option["mass"] * 30))
        if material == 3:
            headroom = TANK - parent.remaining_dv + option["dv"]
            full = min(full, max(1, math.ceil(headroom * 30 / TANK)))
        full = min(full, latest)
        if reference_stay is None:
            stays = (full, max(1, 3 * full // 4), max(1, full // 2))
        elif continuation and material != 3:
            stays = (min(reference_stay, latest),)
        else:
            stays = (min(reference_stay, latest), full)
        for stay in dict.fromkeys(stays):
            child = self.engine.apply_candidate(parent, option, stay)
            if child is None:
                self.stats["invalid transition"] += 1
            else:
                yield child

    def expand(self, parent, window, depth, excluded):
        nominal = window.removed[min(depth, len(window.removed) - 1)]
        controls = tuple(stop.asteroid_id for stop in window.removed[depth:depth + 2])
        # The continuation pass separately probes the rejoin bodies.
        dates = tuple(dict.fromkeys((nominal.arrival_day, *(parent.current_day + d for d in FLIGHTS))))
        best = {}
        tried = {}
        for arrival in dates:
            if not parent.current_day < arrival < MISSION_END:
                continue
            for lane, targets in self.shortlist.lanes(parent, arrival, controls, excluded).items():
                for target in targets:
                    key = target, arrival
                    first_probe = key not in tried
                    if first_probe:
                        tried[key] = self.option(parent, target, arrival)
                        self.stats[f"coarse {lane}"] += 1
                    option = tried[key]
                    if option is None:
                        continue
                    if first_probe:
                        stay = nominal.mining_days if target == nominal.asteroid_id else None
                        yield from self.children(parent, option, stay)
                    # Prefer both lower burn and earlier arrivals when selecting exact dates to refine.
                    priority = option["dv"] + 45 * (arrival - parent.current_day)
                    if lane not in best or priority < best[lane][0]:
                        best[lane] = priority, target, arrival
        for _, target, center in best.values():
            for offset in (-2, -1, 1, 2):
                arrival = center + offset
                if (target, arrival) in tried:
                    continue
                self.stats["fine probes"] += 1
                option = self.option(parent, target, arrival)
                tried[target, arrival] = option
                if option is not None:
                    yield from self.children(parent, option)

    def continue_route(self, parent, suffix, reference_departure):
        """Propagate a small timing beam through every retained downstream visit."""
        if any(stop.asteroid_id in parent.visited_asteroids for stop in suffix):
            self.stats["duplicate in suffix"] += 1
            return []
        frontier = [parent]
        for stop in suffix:
            self.stats["rejoin/continuation stages"] += 1
            gap = stop.arrival_day - reference_departure
            next_frontier = []
            for state in frontier:
                shifted = state.current_day + max(1, gap)
                dates = (stop.arrival_day, shifted, shifted - 2, shifted + 2)
                for arrival in dict.fromkeys(dates):
                    option = self.option(state, stop.asteroid_id, arrival)
                    if option is not None:
                        next_frontier.extend(self.children(
                            state, option, stop.mining_days, continuation=True,
                        ))
            if not next_frontier:
                self.stats["failed continuation"] += 1
                return []
            # Reserve paths with different trade-offs so retiming can carry
            # usable slack through subsequent refuels.
            earliest = min(next_frontier, key=lambda state: (state.current_day, -state.remaining_dv))
            balanced = max(next_frontier, key=lambda state: (
                state.remaining_dv - 100 * state.current_day, rank(state),
            ))
            frontier = list(dict.fromkeys((earliest, balanced)))
            reference_departure = stop.arrival_day + stop.mining_days
        return frontier

    def repair(self, seed, prefix, window):
        frontier = [prefix]
        # Only exclude IDs that occur in every possible continuation.
        excluded = frozenset(
            stop.asteroid_id for stop in (window.rejoins[-1] if window.rejoins else ())
        )
        max_depth = len(window.removed) + 2
        tail = not window.rejoins
        suffix_yield = [0.0, 0.0, 0.0]
        if not tail:
            for stop in window.rejoins[0]:
                kind = int(self.engine.udp.asteroid_materials_types[stop.asteroid_id])
                if kind < 3:
                    suffix_yield[kind] += min(
                        self.engine.udp.asteroid_masses[stop.asteroid_id], stop.mining_days / 30,
                    )

        def priority(state):
            projected = [a + b for a, b in zip(state.collected_materials, suffix_yield)]
            time_value = 0.12 if tail else 0.23
            deficit = sum(max(0, self.target - amount) for amount in projected)
            return (min(projected) - deficit * 0.18
                    + time_value * (MISSION_END - state.current_day) / 30
                    + 0.45 * state.remaining_dv / TANK)

        for depth in range(max_depth + 1):
            if tail:
                if depth:
                    yield from frontier
            elif depth >= max(0, len(window.removed) - 3):
                # Exact continuations cost much more than scoring a partial
                # route. Probe a few time/fuel-diverse parents at each depth.
                ordered = sorted(frontier, key=priority, reverse=True)
                parents = dict.fromkeys((
                    ordered[0], min(frontier, key=lambda state: state.current_day),
                    max(frontier, key=lambda state: state.remaining_dv),
                ))
                for suffix in window.rejoins:
                    previous = seed.route[len(seed.route) - len(suffix) - 1]
                    reference_departure = previous.arrival_day + previous.mining_days
                    for parent in parents:
                        yield from self.continue_route(parent, suffix, reference_departure)
            if depth == max_depth:
                break
            states = []
            pending = [iter(self.expand(parent, window, depth, excluded)) for parent in frontier]
            while pending:
                active = []
                for expansion in pending:
                    child = next(expansion, None)
                    if child is not None:
                        states.append(child)
                        active.append(expansion)
                pending = active
            if not states:
                self.stats["empty frontier"] += 1
                break
            ranked = sorted(pareto_front(states), key=priority, reverse=True)
            diverse = {}
            for state in ranked:
                diverse.setdefault((state.current_id, state.current_day // 4), state)
            near_best = [state for state in ranked if priority(state) >= priority(ranked[0]) - 0.35]
            reserves = () if self.width < 4 else (
                min(near_best, key=lambda state: state.current_day),
                max(near_best, key=lambda state: state.remaining_dv),
            )
            frontier = list(dict.fromkeys((ranked[0], *reserves, *diverse.values(), *ranked)))[:self.width]


def metrics(state, udp):
    flight = ore = fuel = 0
    for previous, stop in zip(state.route, state.route[1:]):
        flight += stop.arrival_day - previous.arrival_day - previous.mining_days
        if int(udp.asteroid_materials_types[stop.asteroid_id]) == 3:
            fuel += stop.mining_days
        else:
            ore += stop.mining_days
    return dict(stops=len(state.route), flight_days=flight, ore_mining_days=ore,
                fuel_mining_days=fuel, material_totals=list(state.collected_materials),
                final_fuel=state.remaining_dv, final_day=state.current_day)


def verified_improvement(engine, state, record):
    if rank(state)[0] <= record + EPSILON:
        return None
    states, minimum = replay(route_arrays(state), engine)
    final = states[-1]
    official = engine.validate_route(final, require_full_route=True)
    check_result(dict(score=rank(state)[0], official_score=rank(final)[0],
                      final_day=state.current_day, remaining_dv=state.remaining_dv,
                      collected_materials=dict(zip(("0", "1", "2"), state.collected_materials))),
                 final, official)
    if official > record + EPSILON:
        return final, minimum, official
    return None


def save_improvement(state, official, output=OUTPUT):
    if not math.isfinite(official) or official <= INCUMBENT_SCORE + EPSILON:
        raise ValueError("Result does not improve the protected incumbent")
    if not math.isclose(official, rank(state)[0], rel_tol=0, abs_tol=EPSILON):
        raise ValueError("Official score does not match the route's material totals")
    for index in range(10_000):
        path = output if index == 0 else output.with_name(f"{output.stem}_{index}{output.suffix}")
        try:
            export_result(state, official, output=path, algorithm="Incumbent-seeded LNS")
        except FileExistsError:
            continue
        return path
    raise FileExistsError("No unused LNS result filename")


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def run(args, engine):
    started = time.perf_counter()
    deadline = started + args.seconds
    budget = Budget(engine.pk.lambert_problem, deadline)
    budget.solve_limit = args.solves
    engine.pk.lambert_problem = budget
    try:
        saved = json.loads(SOURCE.read_text(encoding="utf-8"))
        if saved["official_score"] != INCUMBENT_SCORE:
            raise ValueError("Unexpected protected incumbent score")
        initial, minimum = replay(saved, engine)
        incumbent = initial[-1]
        official = engine.validate_route(incumbent, require_full_route=True)
        check_result(saved, incumbent, official)
        log("incumbent", official_score=official, minimum_arrival_fuel=minimum, **metrics(incumbent, engine.udp))
        reserve_seconds = min(VALIDATION_SECONDS, args.seconds / 4)
        search_deadline = deadline - reserve_seconds
        search_limit = args.solves - args.reserve_solves
        selector = CandidateLanes(engine.np, engine.udp, engine.esa["T_START"].mjd2000, budget.check_time)
        search = RepairSearch(engine, budget, selector, args.width, args.target)
        rng = random.Random(args.seed)
        archive = [incumbent]
        finalists = []
        completed = 0
        windows = args.windows or WINDOWS
        for iteration in range(args.iterations):
            now = time.perf_counter()
            if budget.solves >= search_limit or now >= search_deadline:
                break
            if iteration < len(windows):
                seed = incumbent
            elif iteration % 2:
                seed = max(archive, key=rank)
            else:
                seed = rng.choice(archive)
            first, last = windows[iteration % len(windows)]
            if last == len(incumbent.route):
                last = len(seed.route)
            last = min(last, len(seed.route))
            first = min(first, last)
            if first < 2:
                continue
            if iteration >= len(windows) and last - first >= 4:
                if last != len(seed.route):
                    last -= rng.randrange(min(4, last - first - 2))
                first += rng.randrange(min(5, last - first - 1))
            window = neighborhood(seed.route, first, last)
            remaining = args.iterations - iteration
            # Roll unused budget forward while giving later windows a chance.
            budget.solve_limit = budget.solves + math.ceil((search_limit - budget.solves) / remaining)
            budget.deadline = now + (search_deadline - now) / remaining
            start_solves = budget.solves
            finished = []
            reason = "neighborhood exhausted"
            try:
                if seed == incumbent:
                    prefix = initial[window.prefix_length - 1]
                else:
                    stops = seed.route[:window.prefix_length]
                    prefix = replay({
                        "visited_asteroids": [stop.asteroid_id for stop in stops],
                        "arrival_times": [stop.arrival_day for stop in stops],
                        "mining_times": [stop.mining_days for stop in stops],
                    }, engine)[0][-1]
                for state in search.repair(seed, prefix, window):
                    finished.append(state)
            except SearchLimit as error:
                reason = str(error)
            completed += len(finished)
            archive = retain_complete(incumbent, (*archive, *finished))
            improvements = (state for state in finished if rank(state)[0] > INCUMBENT_SCORE + EPSILON)
            finalists = sorted(dict.fromkeys((*finalists, *improvements)), key=rank, reverse=True)[:8]
            log("window", iteration=iteration + 1, stops=[first, last], reason=reason,
                fresh_solves=budget.solves - start_solves, complete_repairs=len(finished),
                best_screened_score=max(rank(state)[0] for state in archive))
        budget.solve_limit = args.solves
        budget.deadline = deadline
        best = None
        for state in finalists:
            needed = SOLVES_PER_VALIDATED_LEG * (len(state.route) - 1)
            if budget.solves + needed > budget.solve_limit:
                search.stats["validation reserve too small"] += 1
                continue
            try:
                best = verified_improvement(engine, state, official)
            except SearchLimit as error:
                log("validation_budget", reason=str(error))
                break
            except (ValueError, RuntimeError) as error:
                log("validation_rejected", reason=str(error), screened_score=rank(state)[0])
                continue
            if best is not None:
                break
        if best is not None:
            state, minimum, score = best
            path = None if args.smoke else save_improvement(state, score)
            log("improvement", official_score=score, gain=score - official,
                minimum_arrival_fuel=minimum, output=str(path) if path else None,
                **metrics(state, engine.udp))
        cache = search.transfer.cache_info()
        log("summary", official_score=best[2] if best else official, target=args.target,
            target_met=(best[2] if best else official) >= args.target,
            runtime_seconds=time.perf_counter() - started, fresh_solves=budget.solves,
            cache_hits=cache.hits, cache_misses=cache.misses, cache_size=cache.currsize,
            complete_repairs=completed, archive_size=len(archive), pruning_and_probes=dict(search.stats))
        return best[2] if best else official
    finally:
        engine.pk.lambert_problem = budget.lambert


def parse_window(value):
    try:
        first, last = map(int, value.split(":"))
        if 2 <= first <= last <= 44:
            return first, last
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Use FIRST:LAST with 2 <= FIRST <= LAST <= 44")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solves", type=int, default=MAX_SOLVES)
    parser.add_argument("--seconds", type=float, default=TIME_LIMIT)
    parser.add_argument("--reserve-solves", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--width", type=int, default=10)
    parser.add_argument("--window", action="append", type=parse_window, dest="windows")
    parser.add_argument("--target", type=float, default=9.4, help="Guide deficit ranking and report whether this score was reached")
    parser.add_argument("--smoke", action="store_true", help="Bounded replay and search with no export")
    args = parser.parse_args(argv)
    if args.smoke:
        args.solves = min(args.solves, 1200)
        args.seconds = min(args.seconds, 30)
        args.iterations = min(args.iterations, 3)
        args.width = min(args.width, 2)
    baseline_cost = SOLVES_PER_VALIDATED_LEG * INCUMBENT_LEGS
    if not baseline_cost + args.reserve_solves < args.solves <= MAX_SOLVES or args.reserve_solves < baseline_cost:
        parser.error(f"Require at least {baseline_cost} reserve solves and startup headroom, total <= {MAX_SOLVES}")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.iterations < 1 or args.width < 1:
        parser.error("Seconds, iterations and beam width must be positive and finite")
    if not math.isfinite(args.target) or args.target <= 0:
        parser.error("Target must be positive and finite")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import algorithms.beam_search as engine

        run(args, engine)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        log("error", reason=str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
