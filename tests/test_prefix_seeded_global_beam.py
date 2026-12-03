"""Lightweight regressions using synthetic Lambert calls and real transitions."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import math
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from optimization import prefix_seeded_global_beam as beam
from tests.test_anchored_two_stop_search import load_route_helpers


class PrefixBeamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_route_helpers()

    def setUp(self):
        helpers = self.helpers
        self.engine = SimpleNamespace(
            BeamState=helpers.BeamState, RouteStop=helpers.RouteStop,
            apply_candidate=helpers.apply_candidate,
            pk=SimpleNamespace(lambert_problem=Mock(return_value=500)),
            udp=SimpleNamespace(
                asteroids=tuple(range(8)),
                asteroid_materials_types=(3, 0, 3, 1, 2, 1, 0, 2),
                asteroid_masses=(0.9,) * 8,
            ),
        )
        self.engine.calculate_transfer_dv = Mock(side_effect=lambda *args: self.engine.pk.lambert_problem())
        self.budget = beam.Budget(self.engine, 320_000, math.inf)
        self.engine.pk.lambert_problem = self.budget
        self.root = helpers.BeamState(0, 1, 10_000, (0, 0, 0), frozenset({0}),
                                      (helpers.RouteStop(0, 0, 1),))

    def synthetic_search(self, *flags):
        search = object.__new__(beam.Search)
        search.engine = self.engine
        search.budget = self.budget
        search.args = beam.parse_args(list(flags))
        search.ledger = beam.Ledger()
        search.shortlist = Mock(return_value=[2])
        search.lanes = SimpleNamespace(lanes=Mock(return_value={"cheap": (3,)}))
        search.fuel_failures = beam.Counter()
        search.hints = {}
        return search

    def test_all_exact_prefixes_keep_the_replayed_resources_and_visited_ids(self):
        states = tuple(replace(self.root, current_id=i, current_day=d, remaining_dv=8820,
                               collected_materials=(3, 1, 2), visited_asteroids=frozenset({0, i}))
                       for i, d in beam.PREFIXES)
        roots = beam.prefix_roots(states, (707, 6416, 4827))
        self.assertEqual([roots[f"prefix:{i}"][0] for i, _ in beam.PREFIXES], list(states))
        self.assertEqual(tuple(beam.prefix_roots(states, (707,))), ("prefix:707",))
        with self.assertRaises(ValueError):
            beam.prefix_roots([replace(states[0], current_day=362)], (707,))

    def test_full_independent_replay_supplies_prefix_to_an_unrestricted_expansion(self):
        plan = dict(visited_asteroids=[0, 1, 2], arrival_times=[0, 20, 50], mining_times=[1, 15, 15])
        trace, _ = beam.replay(plan, self.engine)
        with patch.object(beam, "PREFIXES", ((1, 35),)):
            prefix = beam.prefix_roots(trace, (1,))["prefix:1"][0]
        search = self.synthetic_search("--no-fuel-lookahead")
        search.lanes.lanes.return_value = {"cheap": (0, 3)}
        children = list(search.expand(prefix))
        self.assertTrue(children)
        self.assertTrue(all(child.route[:2] == prefix.route for child in children))
        self.assertTrue(all(child.current_id == 3 for child in children))
        self.assertNotIn(2, children[0].visited_asteroids)
        self.assertEqual(prefix.remaining_dv, 9500)

    def test_budget_counts_native_calls_in_each_phase_and_supports_320000(self):
        self.budget.begin("expansion", 319_999, math.inf)
        self.budget.solves = 319_998
        self.assertEqual(self.budget.transfer(0, 1, 1, 9), 500)
        self.assertEqual(self.budget.transfer(0, 1, 1, 9), 500)
        with self.assertRaises(beam.SearchLimit):
            self.budget.transfer(0, 1, 1, 10)
        self.budget.begin("validation", 320_000, math.inf)
        self.assertEqual(self.budget.transfer(0, 1, 1, 10), 500)
        self.assertEqual(self.budget.by_phase, {"expansion": 1, "validation": 1})
        self.assertEqual(self.budget.transfer.cache_info().hits, 1)

    def test_failed_lambert_is_cached_but_budget_exhaustion_is_not(self):
        self.budget.native.side_effect = ValueError("Lambert rejected")
        self.assertTrue(math.isnan(self.budget.transfer(0, 1, 1, 9)))
        self.assertTrue(math.isnan(self.budget.transfer(0, 1, 1, 9)))
        self.assertEqual(self.budget.solves, 1)
        self.budget.begin("expansion", 320000, time.perf_counter() - 1)
        with self.assertRaises(beam.SearchLimit):
            self.budget.transfer(0, 1, 1, 10)
        self.assertEqual(self.budget.solves, 1)

    def test_phase_shares_and_separate_prefix_fresh_allocations(self):
        self.assertEqual(beam.phase_caps(0, 100, beam.SHARES),
                         {"discovery": 10, "expansion": 75, "completion": 90, "refinement": 100})
        groups = ["prefix:707", "prefix:6416", "prefix:4827", "fresh"]
        self.assertEqual(dict(beam.split_groups(groups, 0, 200, 0.25)),
                         {"prefix:707": 60, "prefix:6416": 120, "prefix:4827": 150, "fresh": 200})

    def test_ablations_select_historical_lanes_in_prefix_mode(self):
        search = self.synthetic_search("--mode", "prefix")
        self.assertEqual(search.candidates(self.root, 15), {"historical": [2]})
        search.lanes.lanes.assert_not_called()
        search = self.synthetic_search("--no-candidate-lanes")
        self.assertEqual(search.candidates(self.root, 15), {"historical": [2]})

    def test_near_fuel_miss_recovers_an_exact_off_grid_date(self):
        search = self.synthetic_search("--no-fuel-lookahead")
        parent = replace(self.root, remaining_dv=4000)
        self.engine.calculate_transfer_dv.side_effect = lambda s, t, d, a: 3400 if a == 10 else 4300
        children = list(search.expand(parent))
        self.assertTrue(children)
        self.assertEqual({child.route[-1].arrival_day for child in children}, {10})
        self.assertTrue(all(child.remaining_dv == 600 for child in children))
        self.assertGreater(search.fuel_failures["startup", "coarse"], 0)

    def test_targeted_stays_fit_deficits_epochs_and_physical_limits(self):
        self.assertIn(4, beam.targeted_stays(0.9, 1, 40, 100, (0, 9.27, 0), 9.4))
        self.assertIn(6, beam.targeted_stays(0.9, 1, 40, 100, (0, 0, 0), 9.4, (46,)))
        self.assertEqual(beam.targeted_stays(0.9, 1, 1826, 100, (0, 0, 0), 9.4), (1,))
        self.assertEqual(beam.fuel_stay(1000, 3900, 0.9), 10)
        self.assertIsNone(beam.fuel_stay(1000, 3900, 0.1))
        self.assertIsNone(beam.fuel_stay(1000, 11000, 0.9))

    def test_refuel_shortening_rechecks_exact_departure(self):
        search = self.synthetic_search()
        search.shortlist.return_value = [3]
        parent = replace(self.root, remaining_dv=6000)
        option = beam.candidate(self.engine.udp, 2, 20, 5000)
        # Full and half stays find an attractive onward burn, but the minimum
        # ten-day stay changes departure to day 30, where the leg is infeasible.
        self.engine.calculate_transfer_dv.side_effect = lambda s, t, d, a: 8000 if d == 30 else 3900
        self.assertFalse(list(search.refill_options(parent, option, (13, 27))))
        self.assertGreater(search.fuel_failures["startup", "refill retiming"], 0)

    def test_onward_values_real_ore_and_fuel_continuations(self):
        search = self.synthetic_search()
        search.shortlist.return_value = [2]
        low_fuel = replace(self.root, remaining_dv=600)
        reachable = search.onward(low_fuel)
        self.engine.calculate_transfer_dv.side_effect = lambda *args: 800
        self.budget.transfer.cache_clear()
        self.assertGreater(reachable, search.onward(low_fuel))
        self.assertGreater(search.fuel_failures["startup", "lookahead"], 0)

    def test_diverse_beam_protects_platinum_fuel_balanced_and_cohort_states(self):
        def state(i, day, ore, fuel):
            return replace(self.root, current_id=i, current_day=day, collected_materials=ore,
                           remaining_dv=fuel, visited_asteroids=frozenset({0, i}),
                           route=self.root.route + (self.engine.RouteStop(i, day - 1, 1),))
        platinum = state(1, 540, (2, 5, 2), 500)
        fuel = state(2, 550, (2, 2, 2), 10000)
        balanced = state(3, 560, (3.3, 3.3, 3.3), 2200)
        hinted = state(4, 740, (2.9, 2.9, 2.9), 2100)
        early = state(5, 260, (1, 1, 1), 2600)
        result = beam.diverse_beam([platinum, fuel, balanced, hinted, early], 5, {hinted: 0.3}, 9.4)
        self.assertEqual(set(result), {platinum, fuel, balanced, hinted, early})
        self.assertEqual(len(result), 5)

    def test_ledger_counts_duplicate_itineraries_once_and_tracks_furthest_day(self):
        ledger = beam.Ledger()
        ledger.observe("prefix:707", self.root)
        later = replace(self.root, current_day=50,
                        route=self.root.route + (self.engine.RouteStop(3, 49, 1),))
        ledger.observe("prefix:707", later, complete=True)
        ledger.observe("prefix:707", later, complete=True)
        self.assertEqual(ledger.counts["unique_states"], 2)
        self.assertEqual(ledger.counts["unique_completed_itineraries"], 1)
        self.assertEqual(ledger.roots["prefix:707"]["furthest"], 50)

    def test_local_refinement_replays_downstream_constraints(self):
        search = self.synthetic_search()
        trace, _ = beam.replay(dict(visited_asteroids=[0, 1, 3], arrival_times=[0, 4, 9],
                                   mining_times=[1, 4, 2]), self.engine)
        initial = trace[-1]
        beam.local_refine(search, [initial])
        self.assertTrue(search.ledger.finalists)
        for finalist in search.ledger.finalists.values():
            exact, _ = beam.replay(beam.route_arrays(finalist), self.engine)
            self.assertEqual(exact[-1], finalist)

    def test_validation_falls_back_after_an_official_rejection(self):
        first = replace(self.root, collected_materials=(9.8, 9.8, 9.8))
        second = replace(self.root, collected_materials=(9.4, 9.4, 9.4),
                         route=(self.engine.RouteStop(1, 0, 1),))
        approved = (second, 890, 9.4)
        with (patch.object(beam.shared, "verified_improvement",
                          side_effect=[ValueError("ESA rejected"), approved]) as validator,
              redirect_stdout(StringIO())):
            outcome = beam.validate_finalists(self.engine, self.budget, [second, first, first], 8.867)
        self.assertEqual(outcome, approved)
        self.assertEqual([call.args[1] for call in validator.call_args_list], [first, second])

    def test_recall_probes_all_platinum_and_reports_shortlist_coverage(self):
        search = self.synthetic_search("--recall", "1")
        search.shortlist.groups = ((), (3, 5), (), ())
        with redirect_stdout(StringIO()) as stream:
            search.recall([self.root, self.root])
        self.assertIn('"affordable": 2, "shortlisted": 1', stream.getvalue())
        self.assertEqual(self.budget.solves, 2)

    def test_opening_discovery_preserves_historical_roots_and_partial_work(self):
        search = self.synthetic_search("--discover", "--seed", "42")

        class Geometry:
            def __len__(self):
                return 24

            def __getitem__(self, index):
                return list(range(len(self)))

        search.lanes.geometry = Geometry()
        self.engine.np = SimpleNamespace(argsort=lambda data, **kwargs: list(range(len(data))))
        with (patch.object(search, "opening_score", side_effect=[1, beam.SearchLimit("cap")]),
              redirect_stdout(StringIO())):
            roots = search.discover([self.root])
        self.assertEqual(roots[0], self.root)
        self.assertEqual(len(roots), 2)
        self.assertNotEqual(roots[1].current_id, self.root.current_id)

    def test_cli_smoke_and_large_experiment_budgets(self):
        args = beam.parse_args(["--smoke", "--prefix", "707", "--no-fresh"])
        self.assertEqual((args.solves, args.seconds, args.prefixes), (1200, 30, [707]))
        for limit in (46279, 160000, 320000):
            args = beam.parse_args(["--solves", str(limit), "--mode", "historical"])
            self.assertEqual(args.solves, limit)
            self.assertEqual(args.reserve_solves, 512)


if __name__ == "__main__":
    unittest.main()
