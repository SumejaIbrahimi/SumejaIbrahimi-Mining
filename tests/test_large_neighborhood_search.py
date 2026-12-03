"""Test LNS control flow with exact-transition code and synthetic transfers."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import math
import unittest
from unittest.mock import Mock, patch

from optimization import large_neighborhood_search as lns
from tests.test_anchored_two_stop_search import load_route_helpers


class LargeNeighborhoodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route_engine = load_route_helpers()

    def setUp(self):
        helpers = self.route_engine
        self.engine = SimpleNamespace(
            BeamState=helpers.BeamState,
            RouteStop=helpers.RouteStop,
            apply_candidate=helpers.apply_candidate,
            udp=SimpleNamespace(
                asteroids=tuple(range(8)),
                asteroid_materials_types=(3, 0, 3, 1, 2, 1, 0, 2),
                asteroid_masses=(0.9,) * 8,
            ),
        )
        self.root = helpers.BeamState(0, 1, 10_000, (0.0, 0.0, 0.0), frozenset({0}),
                                      (helpers.RouteStop(0, 0, 1),))
        self.engine.calculate_transfer_dv = Mock(return_value=500)
        self.engine.validate_route = Mock(side_effect=lambda state, **kw: min(state.collected_materials))
        self.budget = lns.Budget(Mock(return_value=500), math.inf)
        self.search = lns.RepairSearch(self.engine, self.budget, None, 4)

    def stops(self, *rows):
        return tuple(self.engine.RouteStop(*row) for row in rows)

    def test_audit_windows_use_one_based_inclusive_stops(self):
        route = tuple(range(1, 45))
        early, middle, tail = (lns.neighborhood(route, *bounds) for bounds in lns.WINDOWS)
        self.assertEqual((early.prefix_length, middle.prefix_length, tail.prefix_length), (6, 18, 30))
        self.assertEqual(early.removed, tuple(range(7, 16)))
        self.assertEqual(middle.removed, tuple(range(19, 32)))
        self.assertEqual([suffix[0] for suffix in middle.rejoins], [32, 33, 34])
        self.assertEqual(tail.removed, tuple(range(31, 45)))
        self.assertFalse(tail.rejoins)
        for bounds in ((1, 15), (16, 15), (30, 45)):
            with self.assertRaises(ValueError):
                lns.neighborhood(route, *bounds)

    def test_retimes_distinct_downstream_waypoints_and_checks_every_leg(self):
        root = self.root
        suffix = self.stops((1, 24, 2), (3, 40, 2), (4, 52, 3))

        def transfer(source, target, departure, arrival):
            # The original rejoin is infeasible on every date. Rejoin one
            # stop later, but only at a shifted date and with a new last leg.
            return 11_000 if target == 1 or arrival in (40, 52) else 500

        self.engine.calculate_transfer_dv.side_effect = transfer
        window = lns.neighborhood(root.route + self.stops((2, 10, 2)) + suffix, 2, 2)
        self.assertEqual(self.search.continue_route(root, window.rejoins[0], 12), [])
        outcomes = self.search.continue_route(root, window.rejoins[1], 26)
        self.assertTrue(outcomes)
        for state in outcomes:
            self.assertEqual([stop.asteroid_id for stop in state.route], [0, 3, 4])
            self.assertNotEqual(state.route[1].arrival_day, 40)
            self.assertEqual(state.current_id, 4)
            replayed, _ = lns.replay(lns.route_arrays(state), self.engine)
            self.assertEqual(replayed[-1], state)

    def test_successful_first_leg_does_not_credit_failed_continuation(self):
        self.engine.calculate_transfer_dv.side_effect = lambda source, target, *args: 500 if target == 1 else 9501
        suffix = self.stops((1, 20, 2), (3, 39, 3))
        self.assertEqual(self.search.continue_route(self.root, suffix, 1), [])
        self.assertGreater(self.search.stats["insufficient fuel"], 0)

    def test_duplicates_are_rejected_before_spending_a_solve(self):
        self.assertIsNone(self.search.option(self.root, 0, 10))
        self.assertEqual(self.search.continue_route(self.root, self.stops((0, 20, 1)), 1), [])
        self.engine.calculate_transfer_dv.assert_not_called()
        self.assertEqual(self.search.stats["duplicate"], 1)
        self.assertEqual(self.search.stats["duplicate in suffix"], 1)

    def test_requires_arrival_fuel_before_refill_and_clips_stay_at_deadline(self):
        self.engine.calculate_transfer_dv.return_value = 10_001
        self.assertIsNone(self.search.option(self.root, 2, 10))
        self.assertIsNone(self.search.option(self.root, 1, lns.MISSION_END))
        self.engine.calculate_transfer_dv.return_value = 500
        option = self.search.option(self.root, 1, lns.MISSION_END - 1)
        child, = self.search.children(self.root, option, 30)
        self.assertEqual(child.current_day, lns.MISSION_END)
        self.assertEqual(child.route[-1].mining_days, 1)

    def test_cache_preserves_exact_dates_and_respects_fresh_solve_budget(self):
        self.budget.solve_limit = 3
        self.engine.calculate_transfer_dv.side_effect = lambda *args: self.budget()
        for _ in range(2):
            self.search.option(self.root, 1, 10)
        self.search.option(self.root, 1, 11)
        self.search.transfer(0, 2, 1, 10)
        with self.assertRaises(lns.SearchLimit):
            self.search.option(self.root, 3, 10)
        self.assertEqual(self.budget.solves, 3)
        self.assertEqual(self.search.transfer.cache_info().hits, 1)
        self.budget.deadline = -1
        with self.assertRaises(lns.SearchLimit):
            self.search.option(self.root, 1, 10)

    def test_coarse_candidates_are_followed_by_off_grid_exact_probes(self):
        self.search.shortlist = SimpleNamespace(lanes=lambda *args: {"platinum": (3,)})
        window = lns.neighborhood(self.root.route + self.stops((3, 9, 2)), 2, 2)
        children = list(self.search.expand(self.root, window, 0, frozenset()))
        arrivals = {state.route[-1].arrival_day for state in children}
        self.assertTrue({8, 9, 10}.issubset(arrivals))
        self.assertGreater(self.search.stats["fine probes"], 0)

    def test_tail_repair_can_change_visit_count_order_and_refueling(self):
        def lanes(state, *args):
            return {"cheap": {0: (2,), 2: (4,), 4: (1,), 1: (3,)}.get(state.current_id, ())}
        self.search.shortlist = SimpleNamespace(lanes=lanes)
        window = lns.neighborhood(self.root.route + self.stops((1, 30, 20), (3, 60, 20)), 2, 3)
        outcomes = self.search.repair(self.root, self.root, window)
        complete = next(state for state in outcomes if min(state.collected_materials) > 0)
        self.assertEqual([stop.asteroid_id for stop in complete.route], [0, 2, 4, 1, 3])
        self.assertEqual(lns.replay(lns.route_arrays(complete), self.engine)[0][-1], complete)

    def test_archive_protects_incumbent_and_keeps_resource_tradeoffs(self):
        def state(ore, day, fuel):
            return self.engine.BeamState(0, day, fuel, ore, self.root.visited_asteroids, self.root.route)
        incumbent = state((9, 9, 9), 1827, 1200)
        early = state((8.9, 9.01, 9), 1810, 1000)
        fueled = state((9.1, 8.9, 9), 1820, 7000)
        best = state((9.1, 9.1, 9.1), 1827, 2000)
        poor = state((10, 10, 7), 1500, 9000)
        self.assertEqual(set(lns.retain_complete(incumbent, [early, fueled, best, poor])),
                         {incumbent, early, fueled, best})

    def test_official_promotion_requires_both_full_replay_and_full_validation(self):
        plan = dict(visited_asteroids=[0, 1, 3, 4], arrival_times=[0, 20, 60, 100],
                    mining_times=[1, 27, 27, 27])
        states, _ = lns.replay(plan, self.engine)
        candidate = states[-1]
        self.assertIsNone(lns.verified_improvement(self.engine, candidate, 0.9))
        self.engine.validate_route.assert_not_called()
        self.engine.calculate_transfer_dv.return_value = 11_000
        with self.assertRaises(ValueError):
            lns.verified_improvement(self.engine, candidate, 0.8)
        self.engine.validate_route.assert_not_called()
        self.engine.calculate_transfer_dv.return_value = 500
        self.engine.validate_route.side_effect = None
        self.engine.validate_route.return_value = 0.8
        with self.assertRaises(ValueError):
            lns.verified_improvement(self.engine, candidate, 0.8)
        self.engine.validate_route.return_value = 0.9
        final, minimum, official = lns.verified_improvement(self.engine, candidate, 0.8)
        self.engine.validate_route.assert_called_with(final, require_full_route=True)
        self.assertEqual((candidate, 8500, 0.9), (final, minimum, official))

    def test_export_is_exclusive_and_rejects_a_nonrecord(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "lns_result.json"
            output.write_text("existing", encoding="utf-8")
            with self.assertRaises(ValueError):
                lns.save_improvement(self.root, lns.INCUMBENT_SCORE, output)
            winner = self.engine.BeamState(
                0, 1, 10_000, (9.4, 9.5, 9.6), self.root.visited_asteroids, self.root.route,
            )
            result = lns.save_improvement(winner, 9.4, output)
            self.assertEqual(result.name, "lns_result_1.json")
            self.assertEqual(output.read_text(encoding="utf-8"), "existing")
            self.assertEqual(json.loads(result.read_text(encoding="utf-8"))["official_score"], 9.4)

    def test_smoke_budget_is_bounded_and_windows_are_configurable(self):
        args = lns.parse_args(["--smoke", "--seed", "13", "--window", "19:31"])
        self.assertEqual((args.solves, args.seconds, args.iterations, args.width), (1200, 30, 3, 2))
        self.assertEqual((args.seed, args.windows), (13, [(19, 31)]))
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            lns.parse_args(["--solves", "500"])

    def test_smoke_runs_reserved_validation_and_never_exports(self):
        ids = [0, 1, 3, 4]
        arrivals = [0, 20, 60, 100]
        original = dict(visited_asteroids=ids, arrival_times=arrivals, mining_times=[1, 18, 18, 18],
                        score=0.6, official_score=0.6, final_day=118, remaining_dv=8500,
                        collected_materials={"0": 0.6, "1": 0.6, "2": 0.6})
        improved = dict(original, mining_times=[1, 27, 27, 27])
        winner = lns.replay(improved, self.engine)[0][-1]
        native = Mock(return_value=500)
        self.engine.pk = SimpleNamespace(lambert_problem=native)
        self.engine.calculate_transfer_dv.side_effect = lambda *args: self.engine.pk.lambert_problem()
        self.engine.esa = {"T_START": SimpleNamespace(mjd2000=0)}
        self.engine.np = None

        def validate(state, *, require_full_route):
            self.assertTrue(require_full_route)
            for _ in range(2 * (len(state.route) - 1)):
                self.engine.pk.lambert_problem()
            return min(state.collected_materials)

        self.engine.validate_route.side_effect = validate
        args = lns.parse_args(["--smoke", "--iterations", "1", "--window", "2:4"])
        with TemporaryDirectory() as directory:
            source = Path(directory) / "incumbent.json"
            source.write_text(json.dumps(original), encoding="utf-8")
            with (patch.object(lns, "SOURCE", source), patch.object(lns, "INCUMBENT_SCORE", 0.6),
                  patch.object(lns, "CandidateLanes"), patch.object(lns.RepairSearch, "repair", return_value=[winner]),
                  patch.object(lns, "save_improvement") as save, redirect_stdout(StringIO()) as trace):
                self.assertEqual(lns.run(args, self.engine), 0.9)
            save.assert_not_called()
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), original)
        events = [json.loads(line) for line in trace.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events], ["incumbent", "window", "improvement", "summary"])
        self.assertEqual(events[-1]["fresh_solves"], 18)
        self.assertIs(self.engine.pk.lambert_problem, native)


if __name__ == "__main__":
    unittest.main()
