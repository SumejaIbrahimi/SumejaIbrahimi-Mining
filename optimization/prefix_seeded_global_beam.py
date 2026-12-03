"""Bounded global reconstruction from fresh starts and exact incumbent prefixes."""

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import islice, zip_longest
import json
import math
import random
import time
from types import SimpleNamespace

from optimization import global_multistart_beam as historical
from optimization import large_neighborhood_search as shared
from optimization.four_stop_suffix_search import candidate, check_result, replay
from optimization.global_multistart_beam import MISSION_END, SearchLimit, TANK
from optimization.pareto_tail_search import pareto_front
from optimization.six_stop_suffix_search import route_arrays


PREFIXES = ((707, 361), (6416, 828), (4827, 1183))
OUTPUT = shared.OUTPUT.with_name("prefix_seeded_global_best_result.json")
PHASES = ("discovery", "expansion", "completion", "refinement")
SHARES = (10, 65, 15, 10)


class Budget:
    """One counter at the Lambert boundary, shared by search and both validators."""

    def __init__(self, engine, solves, deadline):
        self.native = engine.pk.lambert_problem
        self.calculate = engine.calculate_transfer_dv
        self.limit = self.cap = solves
        self.deadline = self.phase_deadline = deadline
        self.phase = "startup"
        self.solves = 0
        self.by_phase = Counter()
        self.transfer = lru_cache(maxsize=solves)(self._transfer)

    def begin(self, phase, cap, deadline):
        self.phase = phase
        self.cap = min(cap, self.limit)
        self.phase_deadline = min(deadline, self.deadline)

    def check_time(self):
        if time.perf_counter() >= self.phase_deadline:
            raise SearchLimit("time limit reached")

    def __call__(self, *args, **kwargs):
        self.check_time()
        if self.solves >= self.cap:
            raise SearchLimit("Lambert solve limit reached")
        self.solves += 1
        self.by_phase[self.phase] += 1
        return self.native(*args, **kwargs)

    def _transfer(self, source, departure, target, arrival):
        try:
            return self.calculate(source, target, departure, arrival)
        except SearchLimit:
            raise
        except (RuntimeError, ValueError):
            return math.nan


def prefix_roots(states, requested):
    lookup = {(state.current_id, state.current_day): state for state in states}
    roots = {}
    for asteroid, day in PREFIXES:
        if asteroid in requested:
            if (asteroid, day) not in lookup:
                raise ValueError(f"Protected prefix {asteroid} at day {day} is missing")
            roots[f"prefix:{asteroid}"] = [lookup[asteroid, day]]
    return roots


class LaneShortlist(shared.CandidateLanes):
    """Add bounded orbital coverage and below-cutoff samples to the basic lanes."""

    def __init__(self, engine, budget, seed):
        super().__init__(engine.np, engine.udp, engine.esa["T_START"].mjd2000, budget.check_time)
        self.geometry = engine.np.asarray(engine.esa["data"])[:, 1:4]
        self.seed = seed

    def lanes(self, state, arrival):
        base = super().lanes(state, arrival, (), frozenset())
        day = historical.EPHEMERIS_STEP * round(arrival / historical.EPHEMERIS_STEP)
        positions, velocities = self.ephemerides(day)
        np = self.np
        position = positions[state.current_id]
        velocity = velocities[state.current_id]
        flight = (arrival - state.current_day) * 86400
        cost = (np.linalg.norm(positions - position, axis=1) / flight
                + np.linalg.norm(velocities - velocity, axis=1))
        used = state.visited_asteroids | frozenset(
            target for targets in base.values() for target in targets
        )
        order = np.argsort(cost, kind="stable")
        candidates = list(islice((int(i) for i in order if int(i) not in used), 32))
        source_axis, _, source_inc = self.geometry[state.current_id]
        diverse = sorted(candidates[:12], key=lambda target: (
            -abs(self.geometry[target][0] / source_axis - 1)
            - abs(self.geometry[target][2] - source_inc), cost[target],
        ))
        base["orbital"] = tuple(diverse[:2])
        # Keep a velocity-matched option even when another body is nearer.
        base["timing"] = tuple(sorted(candidates[:12], key=lambda target: (
            np.linalg.norm(velocities[target] - velocity), cost[target],
        ))[:1])
        pool = candidates[12:]
        if pool:
            index = (self.seed + 37 * state.current_id + 13 * arrival) % len(pool)
            base["explore"] = (pool[index],)
        return base


@dataclass
class Ledger:
    """Track exact unique states and a bounded set of distinct strong finishes."""

    seen: set = field(default_factory=set)
    proposals: set = field(default_factory=set)
    roots: dict = field(default_factory=dict)
    finalists: dict = field(default_factory=dict)
    counts: Counter = field(default_factory=Counter)

    def observe(self, label, state, *, complete=False):
        key = state.route
        identity = label if label.startswith("prefix:") else f"fresh:{key[0].asteroid_id}"
        if key not in self.seen:
            self.seen.add(key)
            self.counts["unique_states"] += 1
        report = self.roots.setdefault(identity, {"furthest": 0, "best": state})
        report["furthest"] = max(report["furthest"], state.current_day)
        if shared.rank(state) > shared.rank(report["best"]):
            report["best"] = state
        if state.current_day >= MISSION_END or shared.rank(state)[0] > shared.INCUMBENT_SCORE:
            complete = True
        if complete and key not in self.proposals:
            self.proposals.add(key)
            self.counts["unique_completed_itineraries"] += 1
            self.finalists[key] = state
            if len(self.finalists) > 32:
                del self.finalists[min(self.finalists, key=lambda route: shared.rank(self.finalists[route]))]


def targeted_stays(mass, material, arrival, landing_fuel, totals, score_target, epochs=()):
    stays = set(historical.stays_for(mass, material, arrival, landing_fuel))
    if not stays:
        return ()
    full = max(stays)
    if material != 3:
        stays.add(min(full, max(1, math.ceil(30 * (score_target - totals[material])))))
    for epoch in epochs:
        if 1 <= epoch - arrival <= full:
            stays.add(epoch - arrival)
    return tuple(sorted(stays))


def fuel_stay(landing, burn, deposit, reserve=150):
    required = min(TANK, burn + reserve)
    if not math.isfinite(burn) or not 0 <= burn <= TANK:
        return None
    days = max(1, math.ceil((required - landing) * 30 / TANK - 1e-10))
    if min(TANK, landing + min(deposit, days / 30) * TANK) >= burn:
        return days
    return None


def diverse_beam(states, width, hints, target):
    states = pareto_front(list(dict.fromkeys(states)))
    if not states:
        return []

    def score(state):
        return (historical.projected_minimum(state) + hints.get(state, 0)
                - 0.04 * sum(max(0, target - ore) for ore in state.collected_materials)
                + 0.16 * state.remaining_dv / TANK)

    ranked = sorted(states, key=score, reverse=True)
    origin = {}
    cohorts = {}
    best = {}
    for state in ranked:
        origin.setdefault(state.route[0].asteroid_id, state)
        cohorts.setdefault(state.current_day // 48, state)
        best.setdefault((state.current_id, state.current_day // 5), state)
    selected = dict.fromkeys((
        ranked[0],
        max(ranked, key=lambda s: (hints.get(s, 0), score(s))),
        max(ranked, key=lambda s: (s.collected_materials[1] - s.current_day / 350, score(s))),
        max(ranked, key=lambda s: (min(s.collected_materials), score(s))),
        max(ranked, key=lambda s: (s.remaining_dv, score(s))),
    ))
    # Rotate the two forms of diversity so neither consumes every remaining slot.
    for pair in zip_longest(origin.values(), cohorts.values()):
        for state in pair:
            if state is not None:
                selected[state] = None
    return list(dict.fromkeys((*selected, *best.values(), *ranked)))[:width]


class Search:
    def __init__(self, engine, budget, args, ledger):
        self.engine, self.budget, self.args, self.ledger = engine, budget, args, ledger
        self.shortlist = historical.CatalogShortlist(engine.np, engine.udp,
                                                     engine.esa["T_START"].mjd2000, budget.check_time)
        self.lanes = LaneShortlist(engine, budget, args.seed)
        self.fuel_failures = Counter()
        self.hints = {}

    def edge(self, state, target, arrival, purpose):
        self.budget.check_time()
        if target in state.visited_asteroids or not state.current_day < arrival < MISSION_END:
            return math.nan
        burn = self.budget.transfer(state.current_id, state.current_day, target, arrival)
        if math.isfinite(burn) and burn > state.remaining_dv:
            self.fuel_failures[self.budget.phase, purpose] += 1
        return burn

    def candidates(self, state, arrival):
        if self.args.mode == "improved" and not self.args.no_candidate_lanes:
            return self.lanes.lanes(state, arrival)
        return {"historical": self.shortlist(state, arrival)}

    def onward(self, state):
        """A sampled affordable next step is a ranking signal, not a completion."""
        kind = min(range(3), key=lambda i: state.collected_materials[i])
        best = -0.05
        for flight in (14, 36):
            arrival = state.current_day + flight
            if arrival >= MISSION_END:
                continue
            for target in self.shortlist(state, arrival, kinds=(kind, 3), per_material=1):
                burn = self.edge(state, target, arrival, "lookahead")
                if 0 <= burn <= state.remaining_dv:
                    margin = state.remaining_dv - burn
                    if self.engine.udp.asteroid_materials_types[target] == 3:
                        deposit = min(self.engine.udp.asteroid_masses[target], (MISSION_END - arrival) / 30)
                        margin = min(TANK, margin + deposit * TANK)
                    best = max(best, 0.05 + 0.10 * margin / TANK - flight / 1000)
        return best

    def refill_options(self, parent, option, stays):
        """At sampled exact departure epochs, price the onward edge and refill."""
        target, arrival = option["id"], option["arrival_day"]
        landing = parent.remaining_dv - option["dv"]
        full = max(stays)
        for stay in dict.fromkeys((max(1, full // 2), full)):
            refueled = self.engine.apply_candidate(parent, option, stay)
            if refueled is None:
                continue
            for flight in (14, 24):
                end = refueled.current_day + flight
                if end >= MISSION_END:
                    continue
                kind = min(range(3), key=lambda i: refueled.collected_materials[i])
                for next_id in self.shortlist(refueled, end, kinds=(kind, 3), per_material=1):
                    burn = self.edge(refueled, next_id, end, "refill planning")
                    needed = fuel_stay(landing, burn, option["mass"])
                    if needed is not None and needed <= full:
                        child = self.engine.apply_candidate(parent, option, needed)
                        if child is None:
                            continue
                        # Shortening a stay changes departure and requires a new Lambert solve.
                        exact = self.edge(child, next_id, end, "refill retiming")
                        if 0 <= exact <= child.remaining_dv:
                            self.hints[child] = max(self.hints.get(child, 0), 0.09 + (
                                child.remaining_dv - exact) / (10 * TANK))
                            yield child

    def ore_departure(self, parent, option, stays):
        """Try nearby departure epochs, keeping an extra stay only with an exact next leg."""
        full = max(stays)
        if full < 3:
            return None
        best = None
        for stay in (full - 1, full - 2):
            if stay in stays:
                continue
            child = self.engine.apply_candidate(parent, option, stay)
            if child is None or child.current_day + 14 >= MISSION_END:
                continue
            arrival = child.current_day + 14
            for target in self.shortlist(child, arrival, kinds=(3,), per_material=1):
                burn = self.edge(child, target, arrival, "ore departure timing")
                if 0 <= burn <= child.remaining_dv and (best is None or burn < best[0]):
                    best = burn, child
        if best is not None:
            burn, child = best
            self.hints[child] = 0.06 + (child.remaining_dv - burn) / (10 * TANK)
            return child
        return None

    def expand(self, parent, *, finishing=False):
        improved = self.args.mode == "improved"
        refine = improved and not self.args.no_refine_dates
        lookahead = improved and not self.args.no_fuel_lookahead
        flights = historical.FLIGHT_DAYS
        if refine and finishing:
            flights = (5, 11, 17, 24, 30, 44, 56, 84)
        options = {}
        centers = {}
        for flight in flights:
            arrival = parent.current_day + flight
            if arrival >= MISSION_END:
                continue
            for lane, targets in self.candidates(parent, arrival).items():
                for target in targets:
                    key = target, arrival
                    if key not in options:
                        options[key] = self.edge(parent, target, arrival, "coarse")
                    burn = options[key]
                    if not refine or not 0 <= burn <= min(TANK, parent.remaining_dv + 1000):
                        continue
                    if burn > parent.remaining_dv:
                        criteria = (("near fuel", burn - parent.remaining_dv),)
                    else:
                        criteria = (("cheap", burn), ("early", flight + burn / 600))
                    for method, value in criteria:
                        label = lane, method
                        if label not in centers or value < centers[label][0]:
                            centers[label] = value, target, arrival
        for _, target, center in centers.values():
            for offset in (-2, -1, 1, 2):
                arrival = center + offset
                key = target, arrival
                if key not in options:
                    options[key] = self.edge(parent, target, arrival, "date refinement")
        fuel_options = []
        ore_samples = []
        ore_options = []
        for (target, arrival), burn in options.items():
            if not 0 <= burn <= parent.remaining_dv:
                continue
            option = candidate(self.engine.udp, target, arrival, burn)
            if improved:
                stays = targeted_stays(option["mass"], option["material"], arrival,
                                       parent.remaining_dv - burn, parent.collected_materials,
                                       self.args.target, (arrival + 14, arrival + 21))
            else:
                stays = historical.stays_for(option["mass"], option["material"], arrival,
                                             parent.remaining_dv - burn)
            if lookahead and option["material"] == 3 and stays:
                net = min(TANK, parent.remaining_dv - burn + min(option["mass"], max(stays) / 30) * TANK)
                fuel_options.append(((net - parent.remaining_dv) / (arrival + max(stays) - parent.current_day),
                                     option, stays))
            if lookahead and refine and option["material"] != 3 and stays:
                ore_options.append((option, stays))
            for stay in stays:
                child = self.engine.apply_candidate(parent, option, stay)
                if child is not None:
                    yield child
                    if lookahead and option["material"] != 3 and child.remaining_dv < 3300:
                        ore_samples.append(child)
        for _, option, stays in sorted(fuel_options, key=lambda row: row[0], reverse=True)[:2]:
            yield from self.refill_options(parent, option, stays)
            child = self.engine.apply_candidate(parent, option, max(stays))
            if child is not None:
                self.hints[child] = self.onward(child)
        if ore_samples:
            child = max(ore_samples, key=historical.projected_minimum)
            self.hints[child] = self.onward(child)
        if ore_options:
            option, stays = min(ore_options, key=lambda pair: (
                pair[0]["material"] != 1, pair[0]["dv"], pair[0]["arrival_day"],
            ))
            child = self.ore_departure(parent, option, stays)
            if child is not None:
                yield child

    def discover(self, roots):
        """Screen orbital strata, then price short openings and exact onward legs."""
        if not self.args.discover:
            return roots
        np = self.engine.np
        rng = random.Random(self.args.seed)
        count = len(self.lanes.geometry)
        tested = {state.current_id for state in roots}
        extra = []
        for column in (0, 1, 2):
            order = np.argsort(self.lanes.geometry[:, column], kind="stable")
            for block in range(8):
                index = rng.randrange(block * count // 8, (block + 1) * count // 8)
                asteroid = int(order[index])
                if asteroid in tested:
                    continue
                tested.add(asteroid)
                state = self.engine.BeamState(
                    asteroid, 1, TANK, (0.0, 0.0, 0.0), frozenset({asteroid}),
                    (self.engine.RouteStop(asteroid, 0, 1),),
                )
                try:
                    score = self.opening_score(state)
                except SearchLimit as error:
                    shared.log("discovery_stop", reason=str(error), tested_roots=len(tested))
                    return self.discovery_result(roots, extra)
                if math.isfinite(score):
                    extra.append((score, state))
        return self.discovery_result(roots, extra)

    @staticmethod
    def discovery_result(roots, extra):
        added = [state for _, state in sorted(extra, key=lambda row: row[0], reverse=True)[:6]]
        shared.log("opening_roots", historical=len(roots), added=[state.current_id for state in added])
        return [*roots, *added]

    def opening_score(self, state):
        score = -math.inf
        for arrival in (15, 25, 37):
            for target in self.shortlist(state, arrival, kinds=(1, 3), per_material=1):
                burn = self.edge(state, target, arrival, "opening")
                if 0 <= burn <= state.remaining_dv:
                    option = candidate(self.engine.udp, target, arrival, burn)
                    stay = historical.stays_for(option["mass"], option["material"], arrival, TANK - burn)[-1]
                    child = self.engine.apply_candidate(state, option, stay)
                    if child is not None:
                        continuation = self.onward(child)
                        score = max(score, sum(child.collected_materials) + 2 * continuation
                                    + child.remaining_dv / (5 * TANK) - child.current_day / 300)
        return score

    def recall(self, roots):
        for state in roots[:self.args.recall]:
            arrival = state.current_day + 24
            if arrival >= MISSION_END:
                continue
            selected = {target for targets in self.candidates(state, arrival).values() for target in targets}
            affordable = []
            for target in self.shortlist.groups[1]:
                target = int(target)
                burn = self.edge(state, target, arrival, "recall")
                if 0 <= burn <= state.remaining_dv:
                    affordable.append(target)
            shared.log("platinum_recall", asteroid=state.current_id, departure=state.current_day,
                       arrival=arrival, affordable=len(affordable),
                       shortlisted=sum(target in selected for target in affordable))

    def advance(self, label, frontier, *, finishing=False):
        """Round-robin generation so a phase limit leaves multiple lineages."""
        next_states = []
        pending = deque((state, iter(self.expand(state, finishing=finishing)), False) for state in frontier)
        while pending:
            parent, expansion, generated = pending.popleft()
            try:
                child = next(expansion, None)
            except SearchLimit:
                # Do not count a parent as exhausted merely because the phase ran out.
                break
            if child is None:
                if not generated:
                    self.ledger.observe(label, parent, complete=True)
                continue
            self.ledger.observe(label, child, complete=child.current_day >= MISSION_END)
            if child.current_day < MISSION_END:
                next_states.append(child)
            pending.append((parent, expansion, True))
        if not next_states and (self.budget.solves >= self.budget.cap
                                or time.perf_counter() >= self.budget.phase_deadline):
            return frontier
        return diverse_beam(next_states, self.args.width, self.hints, self.args.target)


def phase_caps(start, end, shares):
    total = sum(shares)
    return dict(zip(PHASES, (start + (end - start) * sum(shares[:i + 1]) / total
                             for i in range(len(shares)))))


def split_groups(groups, start, end, fresh_share):
    weights = {name: (fresh_share if name == "fresh" else 0.5 if name == "prefix:4827" else 1)
               for name in groups}
    prefixes = sum(weight for name, weight in weights.items() if name != "fresh")
    if "fresh" in groups and prefixes:
        weights = {name: weight if name == "fresh" else weight * (1 - fresh_share) / prefixes
                   for name, weight in weights.items()}
    total = sum(weights.values())
    cursor = start
    for name in groups:
        cursor += (end - start) * weights[name] / total
        yield name, cursor


def run_groups(search, groups, cap, deadline, phase, *, finishing=False):
    budget = search.budget
    time_limits = dict(split_groups(groups, time.perf_counter(), deadline, search.args.fresh_share))
    for label, limit in split_groups(groups, budget.solves, cap, search.args.fresh_share):
        budget.begin(phase, int(limit), time_limits[label])
        frontier = groups[label]
        for _ in range(65):
            if not frontier or budget.solves >= budget.cap or time.perf_counter() >= budget.phase_deadline:
                break
            frontier = search.advance(label, frontier, finishing=finishing)
        groups[label] = frontier
        for state in frontier:
            search.ledger.observe(label, state, complete=finishing and state.current_day >= MISSION_END - 30)


def local_refine(search, states):
    """Coordinate retiming on complete schedules; all downstream legs are replayed."""
    engine = search.engine
    adapter = SimpleNamespace(
        BeamState=engine.BeamState, RouteStop=engine.RouteStop, udp=engine.udp,
        apply_candidate=engine.apply_candidate,
        calculate_transfer_dv=lambda s, t, d, a: search.budget.transfer(s, d, t, a),
    )
    for state in states:
        best = state
        indices = list(range(max(1, len(state.route) - 8), len(state.route)))
        for index in indices:
            for field_name, shift in (("arrival_times", -2), ("arrival_times", 1),
                                      ("mining_times", -1), ("mining_times", 1)):
                search.budget.check_time()
                plan = route_arrays(best)
                plan[field_name][index] += shift
                try:
                    retimed = replay(plan, adapter)[0][-1]
                except ValueError:
                    continue
                search.ledger.observe("refinement", retimed, complete=True)
                if shared.rank(retimed) > shared.rank(best):
                    best = retimed


def describe(state, engine):
    platinum = next((stop.arrival_day for stop in state.route[1:]
                     if engine.udp.asteroid_materials_types[stop.asteroid_id] == 1), None)
    return dict(first_platinum_day=platinum, screened_score=shared.rank(state)[0],
                **shared.metrics(state, engine.udp))


def validate_finalists(engine, budget, finalists, incumbent_score):
    seen = set()
    for state in sorted(finalists, key=shared.rank, reverse=True):
        if shared.rank(state)[0] <= incumbent_score + shared.EPSILON:
            break
        if state.route in seen:
            continue
        seen.add(state.route)
        legs = len(state.route) - 1
        if budget.solves + shared.SOLVES_PER_VALIDATED_LEG * legs > budget.cap:
            continue
        try:
            result = shared.verified_improvement(engine, state, incumbent_score)
        except SearchLimit as error:
            shared.log("validation_budget", reason=str(error))
            break
        except (RuntimeError, ValueError) as error:
            shared.log("validation_rejected", reason=str(error), screened_score=shared.rank(state)[0])
            continue
        if result is not None:
            return result
    return None


def run(args, engine):
    start = time.perf_counter()
    deadline = start + args.seconds
    budget = Budget(engine, args.solves, deadline)
    engine.pk.lambert_problem = budget
    try:
        saved = json.loads(shared.SOURCE.read_text(encoding="utf-8"))
        if saved["official_score"] != shared.INCUMBENT_SCORE:
            raise ValueError("Unexpected protected incumbent")
        trace, margin = replay(saved, engine)
        incumbent = trace[-1]
        official = engine.validate_route(incumbent, require_full_route=True)
        check_result(saved, incumbent, official)
        original = describe(incumbent, engine)
        shared.log("incumbent", official_score=official, minimum_arrival_fuel=margin, **original)
        ledger = Ledger()
        search = Search(engine, budget, args, ledger)
        fresh = historical.initial_states(engine.esa["data"], engine.BeamState, engine.RouteStop)
        end = args.solves - args.reserve_solves
        search_deadline = deadline - min(25, args.seconds / 4)
        stops = phase_caps(budget.solves, end, args.shares)
        times = phase_caps(time.perf_counter(), search_deadline, args.shares)
        shared.log("budget", mode=args.mode, search_cap=end, validation_reserve=args.reserve_solves,
                   cumulative_phase_caps=({phase: int(value) for phase, value in stops.items()}
                                          if args.mode != "historical" else {"expansion": end}))
        if args.mode == "historical":
            # Preserve the legacy algorithm and give it the full search allocation.
            budget.begin("expansion", end, search_deadline)
            baseline = historical.GlobalSearch(engine, search.shortlist, budget)
            expand = baseline.expand

            def observed(parent):
                generated = False
                for state, material in expand(parent):
                    generated = True
                    ledger.observe("fresh", state, complete=len(state.route) - 1 >= historical.MAX_LEVELS)
                    yield state, material
                if not generated:
                    ledger.observe("fresh", parent, complete=True)

            baseline.expand = observed
            for finalist in baseline.run(fresh):
                ledger.observe("fresh", finalist, complete=True)
            ledger.counts.update(baseline.stats)
            for key in ("insufficient fuel", "lookahead insufficient fuel"):
                search.fuel_failures["expansion", key] = baseline.stats[key]
            shared.log("historical_stop", reason=baseline.stop_reason, levels=baseline.levels)
        else:
            groups = prefix_roots(trace, args.prefixes)
            budget.begin("discovery", int(stops["discovery"]), times["discovery"])
            if not args.no_fresh:
                groups["fresh"] = search.discover(fresh) if args.shares[0] else fresh
            if args.shares[0]:
                try:
                    search.recall([roots[0] for roots in groups.values()])
                except SearchLimit as error:
                    shared.log("recall_stop", reason=str(error))
            for label, states in groups.items():
                for state in states:
                    ledger.observe(label, state)
            run_groups(search, groups, int(stops["expansion"]), times["expansion"], "expansion")
            groups = {label: states for label, states in groups.items() if states}
            if groups and args.shares[2]:
                run_groups(search, groups, int(stops["completion"]), times["completion"], "completion",
                           finishing=True)
            budget.begin("refinement", end, search_deadline)
            if args.shares[3] and not args.no_local_refinement:
                finalists = sorted(ledger.finalists.values(), key=shared.rank, reverse=True)[:4]
                try:
                    local_refine(search, [*finalists, incumbent])
                except SearchLimit as error:
                    shared.log("refinement_stop", reason=str(error))
        budget.begin("validation", args.solves, deadline)
        verified = validate_finalists(engine, budget, ledger.finalists.values(), official)
        if verified is not None:
            state, margin, score = verified
            path = None if args.smoke else shared.save_improvement(state, score, OUTPUT)
            shared.log("improvement", official_score=score, gain=score - official,
                       minimum_arrival_fuel=margin, output=str(path) if path else None,
                       **describe(state, engine))
            official = score
        for root, report in ledger.roots.items():
            metrics = describe(report["best"], engine)
            shared.log("root", root=root, furthest_day=report["furthest"],
                       resource_delta={key: metrics[key] - original[key] for key in
                                       ("flight_days", "ore_mining_days", "fuel_mining_days", "final_fuel")},
                       material_delta=[a - b for a, b in zip(metrics["material_totals"], original["material_totals"])],
                       **metrics)
        cache = budget.transfer.cache_info()
        screened = max((shared.rank(state)[0] for state in ledger.finalists.values()), default=0.0)
        shared.log("summary", mode=args.mode, official_score=official, target=args.target,
                   best_screened_score=screened, furthest_mission_day=max(
                       (report["furthest"] for report in ledger.roots.values()), default=0,
                   ),
                   target_met=official >= args.target, fresh_solves=budget.solves, solve_limit=args.solves,
                   utilization=budget.solves / args.solves, cache_hits=cache.hits, cache_misses=cache.misses,
                   elapsed_seconds=time.perf_counter() - start, solves_by_phase=dict(budget.by_phase),
                   fuel_failures=[dict(phase=p, purpose=k, count=v) for (p, k), v in search.fuel_failures.items()],
                   counts=dict(ledger.counts))
        return official
    finally:
        engine.pk.lambert_problem = budget.native


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("historical", "prefix", "improved"), default="improved")
    parser.add_argument("--solves", type=int, default=160_000)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--reserve-solves", type=int, default=512)
    parser.add_argument("--shares", type=int, nargs=4, default=SHARES, metavar=("OPEN", "GLOBAL", "FINISH", "LOCAL"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=float, default=9.4)
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--fresh-share", type=float, default=0.25)
    parser.add_argument("--prefix", dest="prefixes", action="append", type=int,
                        choices=[asteroid for asteroid, _ in PREFIXES])
    parser.add_argument("--recall", type=int, default=0, help="Number of checkpoints for complete Platinum scans")
    for flag in ("discover", "no-fresh", "no-prefixes", "no-candidate-lanes",
                 "no-fuel-lookahead", "no-refine-dates", "no-local-refinement", "smoke"):
        parser.add_argument(f"--{flag}", action="store_true")
    args = parser.parse_args(argv)
    args.prefixes = () if args.no_prefixes else (args.prefixes or [asteroid for asteroid, _ in PREFIXES])
    if args.smoke:
        args.solves = min(1200, args.solves)
        args.seconds = min(30, args.seconds)
        args.width = min(3, args.width)
    startup = shared.INCUMBENT_LEGS * shared.SOLVES_PER_VALIDATED_LEG
    if not startup <= args.reserve_solves < args.solves - startup:
        parser.error("Search must leave room for startup and at least 129 reserved validation solves")
    if (not math.isfinite(args.seconds) or args.seconds <= 0 or args.width < 1
            or not math.isfinite(args.target) or args.target <= 0 or not 0 < args.fresh_share < 1
            or min(args.shares) < 0 or args.shares[1] == 0 or args.recall < 0):
        parser.error("Invalid budget, shares, width, target, or recall count")
    if args.mode != "historical" and args.no_fresh and not args.prefixes:
        parser.error("Enable at least one seed group")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        import algorithms.beam_search as engine

        run(args, engine)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        shared.log("error", reason=str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
