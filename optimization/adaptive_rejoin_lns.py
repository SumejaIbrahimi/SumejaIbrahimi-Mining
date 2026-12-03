"""Exact-rejoin-guided LNS with adaptive, bounded repair attempts."""

from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
import math
import random
import time
from types import SimpleNamespace
import json

from optimization import large_neighborhood_search as control
from optimization.four_stop_suffix_search import Budget, check_result, replay
from optimization.global_multistart_beam import MISSION_END, SearchLimit, TANK, VALIDATION_SECONDS
from optimization.pareto_tail_search import pareto_front
from optimization.six_stop_suffix_search import route_arrays


OUTPUT = control.OUTPUT.with_name("adaptive_rejoin_lns_best_result.json")
WINDOWS = ((19, 31), (7, 15), (31, 44))


@dataclass(frozen=True)
class Profile:
    breadth: int = 1
    timing: int = 0
    stays: int = 0
    depth: int = 2
    reach: int = 0


def widen(profile, failures):
    """Return one distinct retry configuration or signal a saturated window."""
    fuel_failure = (failures["continuation fuel"] or failures["rejoin fuel"] or
                    (failures["expansion fuel"] and failures["empty frontier"]))
    if fuel_failure and profile.timing < 2:
        return replace(profile, timing=profile.timing + 1, stays=1)
    if failures["failed continuation"] and profile.reach < 2:
        return replace(profile, reach=profile.reach + 1, timing=max(1, profile.timing))
    if profile.breadth < 3:
        return replace(profile, breadth=profile.breadth + 1, timing=max(1, profile.timing))
    if profile.depth < 5:
        return replace(profile, depth=profile.depth + 1, stays=1)
    if profile.reach < 2 or profile.timing < 2:
        return replace(profile, reach=2, timing=2, stays=1)
    return None


def fingerprint(state):
    data = json.dumps(route_arrays(state), separators=(",", ":"))
    return sha256(data.encode("ascii")).hexdigest()


def rejoin_indices(route, boundary, materials, reach):
    """Include the next refuel and a waypoint past it, if present."""
    indices = list(range(boundary, min(boundary + 3, len(route))))
    refuels = [i for i in range(boundary, len(route)) if materials[route[i].asteroid_id] == 3]
    if refuels:
        refuel = refuels[min(len(refuels) - 1, int(reach == 2))]
        end = min(len(route), refuel + 2)
        indices.extend(range(boundary, end) if reach else range(refuel, end))
    elif reach:
        indices.extend(range(boundary, min(len(route), boundary + 3 + 2 * reach)))
    return tuple(sorted(set(indices)))


def landing_requirement(burns, refills):
    """Minimum fuel on arrival at the first stop of an exact suffix schedule.

    burns connects consecutive suffix stops. refills includes the first stop.
    Infinity means even a full tank at the first stop cannot fly the schedule.
    """
    need = 0.0
    for index in range(len(refills) - 1, -1, -1):
        if index < len(burns):
            need += burns[index]
        if not math.isfinite(need) or need > TANK:
            return math.inf
        need = max(0.0, need - refills[index])
    return need


@dataclass(frozen=True)
class Completion:
    state: object
    checkpoint: object = None
    terminal: bool = False


class AdaptiveSearch(control.RepairSearch):
    def __init__(self, engine, budget, shortlist, width, target):
        super().__init__(engine, budget, shortlist, width, target)
        self.joins = Counter()
        self.first_failures = Counter()
        self.suffix_requirement = lru_cache(maxsize=256)(self._suffix_requirement)

    def probe(self, parent, target, arrival, phase):
        before = self.stats["insufficient fuel"]
        option = self.option(parent, target, arrival)
        if self.stats["insufficient fuel"] != before:
            self.stats[f"{phase} fuel"] += 1
        return option

    def _suffix_requirement(self, suffix):
        burns = [
            self.transfer(a.asteroid_id, a.arrival_day + a.mining_days, b.asteroid_id, b.arrival_day)
            for a, b in zip(suffix, suffix[1:])
        ]
        refills = [self.refill(stop) for stop in suffix]
        return landing_requirement(burns, refills), burns, refills

    def refill(self, stop):
        udp = self.engine.udp
        if udp.asteroid_materials_types[stop.asteroid_id] != 3:
            return 0.0
        return min(udp.asteroid_masses[stop.asteroid_id], stop.mining_days / 30) * TANK

    def stays(self, parent, option, nominal, profile):
        options = list(self.children(parent, option, nominal))
        if profile.stays:
            latest = MISSION_END - option["arrival_day"]
            full = min(latest, math.ceil(option["mass"] * 30))
            if option["material"] == 3:
                headroom = TANK - parent.remaining_dv + option["dv"]
                full = min(full, math.ceil(headroom * 30 / TANK))
            extra = {1, full - 1, full // 3, (5 * full) // 6}
            if nominal is not None:
                extra.update((nominal - 2, nominal + 2))
            for stay in sorted(extra):
                if 1 <= stay <= latest:
                    child = self.engine.apply_candidate(parent, option, stay)
                    if child is not None:
                        options.append(child)
        return tuple(dict.fromkeys(options))

    def expand_adaptive(self, parent, removed, depth, excluded, profile):
        nominal = removed[min(depth, len(removed) - 1)]
        controls = tuple(stop.asteroid_id for stop in removed[depth:depth + 2])
        flights = control.FLIGHTS + ((11, 24, 44, 64, 84) if profile.timing else ())
        if profile.timing == 2:
            flights += (5, 17, 32, 72, 100)
        dates = dict.fromkeys((nominal.arrival_day, *(parent.current_day + day for day in flights)))
        wider_parent = replace(parent, visited_asteroids=parent.visited_asteroids | excluded)
        tried = {}
        refine = {}
        for arrival in dates:
            if not parent.current_day < arrival < MISSION_END:
                continue
            lanes = self.shortlist.lanes(parent, arrival, controls, excluded)
            if profile.breadth > 1:
                lanes["wider"] = self.shortlist(
                    wider_parent, arrival, per_material=profile.breadth,
                )
            for lane, targets in lanes.items():
                for target in targets:
                    key = target, arrival
                    if key not in tried:
                        before = self.stats["expansion fuel"]
                        option = self.probe(parent, target, arrival, "expansion")
                        burn = option["dv"] if option else math.nan
                        if profile.timing and self.stats["expansion fuel"] != before:
                            # Reuse the failed edge to select nearby exact dates.
                            burn = self.transfer(parent.current_id, parent.current_day, target, arrival)
                        tried[key] = option, burn
                        if option is not None:
                            stay = nominal.mining_days if target == nominal.asteroid_id else None
                            yield from self.stays(parent, option, stay, profile)
                    option, burn = tried[key]
                    excess = burn - parent.remaining_dv
                    if option is not None or (profile.timing and 0 < excess <= 1200):
                        label = lane, option is None
                        cost = burn + 45 * (arrival - parent.current_day)
                        if label not in refine or cost < refine[label][0]:
                            refine[label] = cost, target, arrival
        offsets = (-2, -1, 1, 2) if profile.timing < 2 else (-4, -2, -1, 1, 2, 4)
        for (_, near_miss), (_, target, center) in refine.items():
            for offset in offsets:
                arrival = center + offset
                if (target, arrival) in tried:
                    continue
                tried[target, arrival] = None
                option = self.probe(parent, target, arrival, "refinement")
                if near_miss:
                    self.stats["near-fuel date probes"] += 1
                if option is not None:
                    yield from self.stays(parent, option, None, profile)

    def follow(self, parent, suffix, reference_departure, profile, *, fixed=False):
        """Fully fly a fixed or retimed suffix and report its first dead leg."""
        phase = "fixed" if fixed else "retimed"
        waypoint = suffix[0].asteroid_id
        self.joins[waypoint, phase, "attempted"] += 1
        if any(stop.asteroid_id in parent.visited_asteroids for stop in suffix):
            self.first_failures[waypoint, phase, waypoint, "duplicate suffix ID"] += 1
            return []
        if fixed:
            if suffix[0].arrival_day <= parent.current_day:
                self.first_failures[waypoint, phase, waypoint, "anchor date elapsed"] += 1
                return []
            burn = self.transfer(parent.current_id, parent.current_day, waypoint, suffix[0].arrival_day)
            if not math.isfinite(burn) or burn < 0:
                self.first_failures[waypoint, phase, waypoint, "invalid Lambert"] += 1
                return []
            if burn > parent.remaining_dv:
                self.stats["rejoin fuel"] += 1
                self.first_failures[waypoint, phase, waypoint, "incoming fuel"] += 1
                return []
            required, burns, refills = self.suffix_requirement(suffix)
            if burn + required > parent.remaining_dv + 1e-6:
                self.stats["rejoin fuel"] += 1
                landing = parent.remaining_dv - burn
                for stop, edge, refill in zip(suffix[1:], burns, refills):
                    landing = min(TANK, landing + refill) - edge
                    if not math.isfinite(landing) or landing < 0:
                        reason = "fuel (backward screen)" if math.isfinite(landing) else "invalid Lambert"
                        self.first_failures[waypoint, phase, stop.asteroid_id, reason] += 1
                        break
                return []
        frontier = [(parent, None)]
        for stop in suffix:
            next_frontier = []
            failures = Counter()
            gap = stop.arrival_day - reference_departure
            for state, checkpoint in frontier:
                shifted = state.current_day + max(1, gap)
                dates = [stop.arrival_day]
                if not fixed:
                    offsets = (0, -2, 2) if profile.timing == 0 else (0, -1, 1, -3, 3, -6, 6)
                    dates.extend(shifted + offset for offset in offsets)
                    if profile.timing == 2:
                        dates.extend((stop.arrival_day - 4, stop.arrival_day + 4, shifted + 12))
                for arrival in dict.fromkeys(dates):
                    before = self.stats["continuation fuel"]
                    option = self.probe(state, stop.asteroid_id, arrival, "continuation")
                    if option is None:
                        reason = ("time/deadline" if not state.current_day < arrival < MISSION_END else
                                  "fuel" if self.stats["continuation fuel"] != before else "invalid Lambert")
                        failures[reason] += 1
                        continue
                    if fixed:
                        child = self.engine.apply_candidate(state, option, stop.mining_days)
                        children = () if child is None else (child,)
                    elif option["material"] == 3 or profile.stays:
                        children = self.stays(state, option, stop.mining_days, profile)
                    else:
                        children = self.children(state, option, stop.mining_days, continuation=True)
                    for child in children:
                        next_frontier.append((child, checkpoint or child))
            if not next_frontier:
                self.stats["failed continuation"] += 1
                reason = "/".join(sorted(failures)) if failures else "invalid stay"
                self.first_failures[waypoint, phase, stop.asteroid_id, reason] += 1
                return []
            frontier = list(dict.fromkeys((
                min(next_frontier, key=lambda item: (item[0].current_day, -item[0].remaining_dv)),
                max(next_frontier, key=lambda item: (item[0].remaining_dv, -item[0].current_day)),
                max(next_frontier, key=lambda item: (
                    control.rank(item[0]), -abs(item[0].current_day - stop.arrival_day - stop.mining_days),
                )),
            )))
            reference_departure = stop.arrival_day + stop.mining_days
        self.joins[waypoint, phase, "succeeded"] += 1
        return [Completion(state, checkpoint) for state, checkpoint in frontier]

    def repair_window(self, seed, trace, first, last, profile):
        route = seed.route
        prefix = trace[first - 2]
        removed = route[first - 1:last]
        udp = self.engine.udp
        indices = rejoin_indices(route, last, udp.asteroid_materials_types, profile.reach)
        excluded = frozenset(stop.asteroid_id for stop in route[indices[-1]:]) if indices else frozenset()
        expected = prefix.collected_materials
        if indices:
            totals = list(expected)
            for stop in route[last:]:
                material = udp.asteroid_materials_types[stop.asteroid_id]
                if material < 3:
                    totals[material] += min(stop.mining_days / 30, udp.asteroid_masses[stop.asteroid_id])
            expected = tuple(totals)

        def priority(state):
            projected = [value + after - before for value, after, before in
                         zip(state.collected_materials, expected, prefix.collected_materials)]
            deficit = sum(max(0, self.target - amount) for amount in projected)
            return min(projected) - 0.2 * deficit - 0.008 * state.current_day + 0.00005 * state.remaining_dv

        frontier = [prefix]
        max_depth = len(removed) + profile.depth
        for depth in range(max_depth + 1):
            protected = trace[first - 2 + depth] if depth <= len(removed) else None
            if protected is not None and protected not in frontier:
                frontier.append(protected)
            ranked = sorted(frontier, key=priority, reverse=True)
            earliest = min(ranked, key=lambda state: state.current_day)
            fueled = max(ranked, key=lambda state: state.remaining_dv)
            material = max(ranked, key=lambda state: sum(
                min(self.target, total) for total in state.collected_materials
            ))
            confirmed = []
            if indices:
                retiming_slots = 2 + profile.reach
                for index in indices:
                    previous = route[index - 1]
                    departure = previous.arrival_day + previous.mining_days
                    # Probe throughout expansion once a parent has approached
                    # the boundary in time or reached half the original depth.
                    eligible = [state for state in dict.fromkeys((ranked[0], earliest, fueled, material, protected))
                                if state is not None and (
                                    depth * 2 >= len(removed) or state.current_day >= departure - 80
                                )]
                    for parent in eligible:
                        fixed = self.follow(parent, route[index:], departure, profile, fixed=True)
                        if fixed:
                            confirmed.append(parent)
                            yield from fixed
                        elif (retiming_slots and parent == eligible[0]
                              and (profile.timing or depth >= len(removed) - 2)):
                            retiming_slots -= 1
                            flexible = self.follow(parent, route[index:], departure, profile)
                            if flexible:
                                confirmed.append(parent)
                                yield from flexible
            elif depth:
                for state in frontier:
                    if state.current_day >= MISSION_END - 30 or control.rank(state)[0] > control.INCUMBENT_SCORE:
                        yield Completion(state, terminal=True)
                    else:
                        self.stats["unfinished terminal branches"] += 1
            if depth == max_depth:
                self.stats["depth cap"] += 1
                break
            protected_lane = () if protected is None else (protected,)
            parents = dict.fromkeys((*protected_lane, *confirmed[:2], fueled, material, earliest, *ranked))
            children = []
            # Limit the cost of a single parent monopolizing a tight window.
            pending = deque(iter(self.expand_adaptive(parent, removed, depth, excluded, profile))
                            for parent in list(parents)[:self.width])
            while pending:
                expansion = pending.popleft()
                child = next(expansion, None)
                if child is not None:
                    children.append(child)
                    pending.append(expansion)
            if not children:
                self.stats["empty frontier"] += 1
                if depth < len(removed):
                    frontier = []
                    continue
                break
            ranked = sorted(pareto_front(children), key=priority, reverse=True)
            buckets = {}
            for state in ranked:
                buckets.setdefault((state.current_id, state.current_day // 5), state)
            # Keep extra candidates until the next rejoin probe. Expansion
            # still respects width; the extra states supply independent lanes.
            reserves = (min(ranked, key=lambda s: s.current_day), max(ranked, key=lambda s: s.remaining_dv),
                        max(ranked, key=lambda s: sum(min(self.target, ore) for ore in s.collected_materials)))
            frontier = list(dict.fromkeys((ranked[0], *reserves, *buckets.values())))[:self.width + 3]


def tradeoff(candidate, incumbent, checkpoints):
    """Compare complete scores or actual resources after a shared waypoint."""
    final = candidate.state
    gain = control.rank(final)[0] - control.rank(incumbent)[0]
    checkpoint = candidate.checkpoint
    reference = checkpoints.get(checkpoint.current_id) if checkpoint is not None else None
    base, other = (checkpoint, reference) if reference is not None else (final, incumbent)
    days = other.current_day - base.current_day
    fuel = base.remaining_dv - other.remaining_dv
    ore = tuple(a - b for a, b in zip(base.collected_materials, other.collected_materials))
    loss = sum(max(0, -delta) for delta in ore)
    # Charge even a combined time/fuel advantage for lost ore. This is a
    # screening heuristic only, since saved fuel need not translate to days.
    net_days = days + fuel * 30 / TANK - 30 * loss
    useful = gain > control.EPSILON or (reference is not None and (
        ((days >= 3 or fuel >= 400) and net_days >= 2) or
        (max(ore) >= 0.12 and sum(ore) >= 0.04 and net_days >= -5)
    ))
    return useful, dict(score_gain=gain, days_saved=days, fuel_gain=fuel,
                        ore_delta=ore, comparable_checkpoint=reference.current_id if reference else None,
                        net_days=net_days)


def disjoint(left, right):
    return left[1] < right[0] or right[1] < left[0]


def select_archive(entries, size=8):
    """Preserve distinct resource leaders among comparable complete routes."""
    ordered = sorted(entries, key=lambda key: (
        entries[key][1]["score_gain"] > control.EPSILON,
        entries[key][1]["net_days"], entries[key][1]["score_gain"],
    ), reverse=True)
    selected = dict.fromkeys(ordered[:2])
    comparable = [key for key in ordered if entries[key][1]["comparable_checkpoint"] is not None]
    objectives = (
        lambda delta: delta["days_saved"],
        lambda delta: delta["fuel_gain"],
        *(lambda delta, kind=kind: delta["ore_delta"][kind] for kind in range(3)),
    )
    if comparable:
        for objective in objectives:
            selected[max(comparable, key=lambda key: objective(entries[key][1]))] = None
    return {key: entries[key] for key in list(dict.fromkeys((*selected, *ordered)))[:size]}


def cached_replay(search, state):
    engine = search.engine
    adapter = SimpleNamespace(
        udp=engine.udp, BeamState=engine.BeamState, RouteStop=engine.RouteStop,
        apply_candidate=engine.apply_candidate,
        calculate_transfer_dv=lambda s, t, d, a: search.transfer(s, d, t, a),
    )
    return replay(route_arrays(state), adapter)[0]


def run(args, engine):
    start = time.perf_counter()
    deadline = start + args.seconds
    budget = Budget(engine.pk.lambert_problem, deadline)
    budget.solve_limit = args.solves
    engine.pk.lambert_problem = budget
    try:
        saved = json.loads(control.SOURCE.read_text(encoding="utf-8"))
        initial, minimum = replay(saved, engine)
        incumbent = initial[-1]
        official = engine.validate_route(incumbent, require_full_route=True)
        check_result(saved, incumbent, official)
        if saved["official_score"] != control.INCUMBENT_SCORE:
            raise ValueError("Unexpected protected incumbent")
        control.log("incumbent", official_score=official, minimum_arrival_fuel=minimum,
                    **control.metrics(incumbent, engine.udp))
        return experiment(args, engine, budget, deadline, start, initial, official)
    finally:
        engine.pk.lambert_problem = budget.lambert


def experiment(args, engine, budget, deadline, start, initial, official):
    incumbent = initial[-1]
    incumbent_key = fingerprint(incumbent)
    search_limit = args.solves - args.reserve_solves
    search_deadline = deadline - min(VALIDATION_SECONDS, args.seconds / 4)
    shortlist = control.CandidateLanes(engine.np, engine.udp, engine.esa["T_START"].mjd2000,
                                      budget.check_time)
    search = AdaptiveSearch(engine, budget, shortlist, args.width, args.target)
    startup_solves = budget.solves
    windows = tuple(args.windows or WINDOWS)
    queue = deque((incumbent, bounds, Profile(), ()) for bounds in windows)
    rng = random.Random(args.seed)
    seen = {incumbent_key}
    attempted = set()
    leaders = {}
    archive = {}
    counters = Counter()
    checkpoints = {state.current_id: state for state in initial}
    while queue and counters["attempts"] < args.iterations:
        now = time.perf_counter()
        if budget.solves >= search_limit or now >= search_deadline:
            break
        seed, bounds, profile, ancestry = queue.popleft()
        first, last = bounds
        if seed != incumbent:
            # Map original one-based anchors to the variant's retained IDs.
            indices = {stop.asteroid_id: index for index, stop in enumerate(seed.route, 1)}
            first = indices.get(incumbent.route[first - 1].asteroid_id, 0)
            last = len(seed.route) if last == len(incumbent.route) else indices.get(
                incumbent.route[last - 1].asteroid_id, 0,
            )
            if not 2 <= first <= last <= len(seed.route):
                counters["missing combination anchors"] += 1
                continue
        seed_key = fingerprint(seed)
        key = seed_key, first, last, profile
        if key in attempted:
            counters["repeated configurations skipped"] += 1
            continue
        attempted.add(key)
        counters["attempts"] += 1
        if ancestry:
            counters["combination attempts"] += 1
        divisions = min(5, args.iterations - counters["attempts"] + 1)
        budget.solve_limit = budget.solves + math.ceil((search_limit - budget.solves) / divisions)
        budget.deadline = now + (search_deadline - now) / divisions
        start_solves = budget.solves
        snapshot = search.stats.copy()
        reason = "neighborhood exhausted"
        new_seeds = []
        try:
            trace = initial if seed == incumbent else cached_replay(search, seed)
            counters["independent incumbent controls" if seed == incumbent else "alternative seed controls"] += 1
            control.log("control", seed=seed_key, window=[first, last], score=control.rank(trace[-1])[0])
            for outcome in search.repair_window(seed, trace, first, last, profile):
                state = outcome.state
                identity = fingerprint(state)
                counters["terminal emissions" if outcome.terminal else "internal emissions"] += 1
                if identity in seen:
                    counters["duplicate emissions"] += 1
                    if identity == incumbent_key:
                        counters["incumbent duplicate emissions"] += 1
                    continue
                seen.add(identity)
                counters["unique terminal completions" if outcome.terminal else "unique internal repairs"] += 1
                if control.rank(state)[0] > official + control.EPSILON:
                    leaders[identity] = state
                useful, delta = tradeoff(outcome, incumbent, checkpoints)
                if useful:
                    archive = select_archive({**archive, identity: (state, delta)})
                if useful and identity in archive:
                    counters["archive admissions"] += 1
                    new_seeds.append(identity)
                    control.log("archive_admitted", itinerary=identity, **delta)
                else:
                    counters["archive rejections"] += 1
                    control.log("archive_rejected", itinerary=identity,
                                reason="archive capacity" if useful else "insufficient comparable advantage", **delta)
        except SearchLimit as error:
            reason = str(error)
        failures = search.stats - snapshot
        next_profile = widen(profile, failures)
        if next_profile is not None:
            queue.append((seed, bounds, next_profile, ancestry))
        remaining_windows = [window for window in windows
                             if all(disjoint(window, used) for used in (*ancestry, bounds))]
        rng.shuffle(remaining_windows)
        admitted = [identity for identity in new_seeds if identity in archive]
        if admitted and remaining_windows:
            alternative, _ = max((archive[identity] for identity in admitted), key=lambda item: (
                item[1]["score_gain"] > control.EPSILON, item[1]["net_days"], item[1]["score_gain"],
            ))
            queue.appendleft((alternative, remaining_windows[0], Profile(), (*ancestry, bounds)))
            counters["disjoint combinations scheduled"] += 1
        control.log("window", seed=seed_key, window=[first, last], prior_windows=ancestry,
                    profile=asdict(profile), reason=reason,
                    fresh_solves=budget.solves - start_solves, counts=dict(failures))

    search_solves = budget.solves - startup_solves
    budget.solve_limit = args.solves
    budget.deadline = deadline
    for candidate in sorted(leaders.values(), key=control.rank, reverse=True):
        if budget.solves + control.SOLVES_PER_VALIDATED_LEG * (len(candidate.route) - 1) > args.solves:
            counters["insufficient validation reserve"] += 1
            continue
        try:
            verified = control.verified_improvement(engine, candidate, official)
        except SearchLimit as error:
            control.log("validation_budget", reason=str(error))
            break
        except (RuntimeError, ValueError) as error:
            control.log("validation_rejected", reason=str(error))
            continue
        if verified:
            final, margin, score = verified
            path = None if args.smoke else control.save_improvement(final, score, OUTPUT)
            control.log("improvement", official_score=score, gain=score - official,
                        minimum_arrival_fuel=margin, output=str(path) if path else None,
                        **control.metrics(final, engine.udp))
            official = score
            break
    cache = search.transfer.cache_info()
    control.log("summary", official_score=official, target=args.target, target_met=official >= args.target,
                fresh_solves=budget.solves, solve_limit=args.solves, utilization=budget.solves / args.solves,
                startup_solves=startup_solves, search_solves=search_solves,
                final_validation_solves=budget.solves - startup_solves - search_solves,
                runtime_seconds=time.perf_counter() - start, time_limit=args.seconds,
                cache_hits=cache.hits, cache_misses=cache.misses, archive_size=len(archive),
                unique_itineraries=len(seen) - 1,
                counts=dict(counters), search_counts=dict(search.stats),
                rejoins=[dict(waypoint=a, mode=b, outcome=c, count=n)
                         for (a, b, c), n in search.joins.items()],
                first_failed_legs=[dict(waypoint=a, mode=b, asteroid=c, reason=d, count=n)
                                   for (a, b, c, d), n in search.first_failures.items()])
    return official


def main(argv=None):
    args = control.parse_args(argv)
    try:
        import algorithms.beam_search as engine

        run(args, engine)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        control.log("error", reason=str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
