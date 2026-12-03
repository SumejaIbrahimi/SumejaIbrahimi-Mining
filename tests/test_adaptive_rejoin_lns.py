"""Regression tests with synthetic transfers and the real state transition."""

from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from optimization import adaptive_rejoin_lns as adaptive
from optimization import large_neighborhood_search as control
from tests.test_anchored_two_stop_search import load_route_helpers


class AdaptiveRejoinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = load_route_helpers()

    def setUp(self):
        self.engine = SimpleNamespace(
            BeamState=self.helpers.BeamState, RouteStop=self.helpers.RouteStop,
            apply_candidate=self.helpers.apply_candidate,
            udp=SimpleNamespace(asteroids=tuple(range(9)),
                                asteroid_materials_types=(3, 0, 3, 1, 2, 0, 3, 1, 2),
                                asteroid_masses=(0.9,) * 9),
            calculate_transfer_dv=Mock(return_value=500),
            np=None, esa={"T_START": SimpleNamespace(mjd2000=0)},
        )
        self.budget = adaptive.Budget(Mock(return_value=500), math.inf)
        self.selector = Mock()
        self.selector.lanes.return_value = {}
        self.selector.return_value = ()
        self.search = adaptive.AdaptiveSearch(self.engine, self.budget, self.selector, 6, 9.4)
        self.trace, _ = adaptive.replay({
            "visited_asteroids": list(range(8)),
            "arrival_times": [0, 20, 50, 80, 110, 140, 170, 200],
            "mining_times": [1, 15, 15, 15, 15, 15, 15, 15],
        }, self.engine)
        self.engine.calculate_transfer_dv.reset_mock()

    def test_backward_requirement_accounts_for_refill_order_and_capacity(self):
        self.assertEqual(adaptive.landing_requirement([4000, 7000], [1000, 3000, 9000]), 7000)
        self.assertEqual(adaptive.landing_requirement([9000, 7000], [0, 8000, 0]), 9000)
        self.assertTrue(math.isinf(adaptive.landing_requirement([9000, 7000], [9000, 0, 0])))
        self.assertTrue(math.isinf(adaptive.landing_requirement([math.nan], [0, 0])))

    def test_fixed_join_matches_exact_replay_and_reports_waypoint(self):
        parent = self.trace[2]
        suffix = self.trace[-1].route[3:]
        result, = self.search.follow(parent, suffix, parent.current_day, adaptive.Profile(), fixed=True)
        self.assertEqual(result.state, self.trace[-1])
        self.assertEqual(result.checkpoint, self.trace[3])
        self.assertEqual(self.search.joins[3, "fixed", "succeeded"], 1)
        calls = self.engine.calculate_transfer_dv.call_count
        self.search.follow(parent, suffix, parent.current_day, adaptive.Profile(), fixed=True)
        self.assertEqual(self.engine.calculate_transfer_dv.call_count, calls)

    def test_continuation_failure_reports_first_failed_leg_and_phase_fuel(self):
        parent = self.trace[2]
        suffix = self.trace[-1].route[3:]
        self.engine.calculate_transfer_dv.side_effect = lambda s, t, d, a: 11000 if t == 4 else 500
        self.assertFalse(self.search.follow(parent, suffix, parent.current_day, adaptive.Profile(timing=1)))
        self.assertEqual(self.search.first_failures[3, "retimed", 4, "fuel"], 1)
        self.assertGreater(self.search.stats["continuation fuel"], 0)
        self.assertEqual(self.search.stats["expansion fuel"], 0)
        self.assertFalse(self.search.follow(parent, suffix, parent.current_day, adaptive.Profile(), fixed=True))
        self.assertEqual(self.search.first_failures[3, "fixed", 4, "fuel (backward screen)"], 1)

    def test_retiming_escapes_fixed_date_and_replays_through_end(self):
        parent = self.trace[2]
        suffix = self.trace[-1].route[3:]
        self.engine.calculate_transfer_dv.side_effect = lambda s, t, d, a: 11000 if t == 3 and a == 80 else 500
        profile = adaptive.Profile(timing=1, stays=1)
        self.assertFalse(self.search.follow(parent, suffix, parent.current_day, profile, fixed=True))
        completions = self.search.follow(parent, suffix, parent.current_day, profile)
        self.assertTrue(completions)
        for item in completions:
            self.assertNotEqual(item.state.route[3].arrival_day, 80)
            self.assertEqual(adaptive.cached_replay(self.search, item.state)[-1], item.state)

    def test_waypoint_past_refuel_allows_refuel_replacement_and_duplicate_guard(self):
        seed = self.trace[-1]
        materials = self.engine.udp.asteroid_materials_types
        self.assertIn(7, adaptive.rejoin_indices(seed.route, 3, materials, 0))
        self.assertNotIn(6, adaptive.rejoin_indices(seed.route, 2, materials, 0))
        self.assertIn(7, adaptive.rejoin_indices(seed.route, 2, materials, 2))
        parent = self.trace[2]
        self.assertFalse(self.search.follow(parent, seed.route[2:], parent.current_day, adaptive.Profile()))
        self.assertEqual(self.search.first_failures[2, "retimed", 2, "duplicate suffix ID"], 1)
        alternative = self.engine.apply_candidate(parent, {
            "id": 8, "arrival_day": 90, "dv": 500, "material": 2, "mass": 0.9,
        }, 15)
        result, = self.search.follow(alternative, seed.route[7:], self.trace[6].current_day,
                                     adaptive.Profile(), fixed=True)
        self.assertNotIn(6, result.state.visited_asteroids)
        self.assertIn(8, result.state.visited_asteroids)

    def test_protected_control_survives_an_empty_expansion(self):
        seed = self.trace[-1]
        with patch.object(self.search, "expand_adaptive", return_value=iter(())):
            completions = list(self.search.repair_window(seed, self.trace, 2, 4, adaptive.Profile()))
        self.assertTrue(any(item.state == seed for item in completions))
        self.assertGreater(self.search.stats["empty frontier"], 0)

    def test_failure_adaptation_changes_fingerprint_configuration(self):
        profile = adaptive.Profile()
        retry = adaptive.widen(profile, Counter({"rejoin fuel": 2}))
        self.assertEqual((retry.timing, retry.stays), (1, 1))
        self.assertGreater(adaptive.widen(replace(retry, timing=2),
                                         Counter({"failed continuation": 1})).reach, 0)
        self.assertGreater(adaptive.widen(profile, Counter({"empty frontier": 1})).breadth, 1)
        self.assertIsNone(adaptive.widen(adaptive.Profile(3, 2, 1, 5, 2), Counter()))
        self.assertEqual(adaptive.fingerprint(self.trace[-1]), adaptive.fingerprint(self.trace[-1]))
        self.assertNotEqual(adaptive.fingerprint(self.trace[-1]), adaptive.fingerprint(self.trace[-2]))

    def test_near_fuel_miss_refines_dates_without_relaxing_fuel(self):
        root = self.trace[0]
        self.selector.lanes.return_value = {"cheap": (1,)}
        self.engine.calculate_transfer_dv.side_effect = lambda s, t, d, a: 500 if a == 10 else 10500
        children = list(self.search.expand_adaptive(root, self.trace[-1].route[1:2], 0,
                                                    frozenset(), adaptive.Profile(timing=1)))
        self.assertTrue(children)
        self.assertTrue(all(child.route[-1].arrival_day == 10 for child in children))
        self.assertGreater(self.search.stats["near-fuel date probes"], 0)
        self.assertGreater(self.search.stats["expansion fuel"], 0)

    def test_checkpoint_tradeoff_can_admit_a_lower_score_without_admitting_short_tail(self):
        incumbent = replace(self.trace[-1], collected_materials=(9, 9, 9))
        checkpoint = self.trace[3]
        alternative = replace(incumbent, collected_materials=(8.5, 9, 9))
        earlier = replace(checkpoint, current_day=checkpoint.current_day - 8)
        useful, delta = adaptive.tradeoff(adaptive.Completion(alternative, earlier),
                                          incumbent, {checkpoint.current_id: checkpoint})
        self.assertTrue(useful)
        self.assertEqual(delta["days_saved"], 8)
        self.assertEqual(delta["score_gain"], -0.5)
        self.assertFalse(adaptive.tradeoff(adaptive.Completion(alternative, terminal=True),
                                           incumbent, {})[0])
        self.assertTrue(adaptive.disjoint((7, 15), (19, 31)))
        self.assertFalse(adaptive.disjoint((19, 31), (31, 44)))

    def test_archive_reserves_different_checkpoint_advantages(self):
        base = dict(score_gain=-0.6, comparable_checkpoint=3, days_saved=0, fuel_gain=0,
                    ore_delta=(0, 0, 0), net_days=0)
        entries = {str(i): (self.trace[-1], dict(base, net_days=i)) for i in range(7)}
        entries["early"] = self.trace[-1], dict(base, days_saved=8)
        entries["fuel"] = self.trace[-1], dict(base, fuel_gain=800)
        entries["platinum"] = self.trace[-1], dict(base, ore_delta=(0, 0.3, 0))
        kept = adaptive.select_archive(entries)
        self.assertEqual(len(kept), 8)
        self.assertTrue({"early", "fuel", "platinum"}.issubset(kept))

    def test_repeated_jobs_skip_and_emissions_are_counted_separately(self):
        args = control.parse_args(["--smoke", "--window", "2:4", "--window", "2:4"])
        incumbent = self.trace[-1]
        with (patch.object(control, "CandidateLanes", return_value=self.selector),
              patch.object(adaptive, "widen", return_value=None),
              patch.object(adaptive.AdaptiveSearch, "repair_window",
                           return_value=[adaptive.Completion(incumbent)] * 2) as repair,
              patch.object(control, "save_improvement") as save, redirect_stdout(StringIO()) as stream):
            now = adaptive.time.perf_counter()
            result = adaptive.experiment(args, self.engine, self.budget, now + args.seconds, now,
                                         self.trace, control.rank(incumbent)[0])
        self.assertEqual(result, control.rank(incumbent)[0])
        repair.assert_called_once()
        save.assert_not_called()
        summary = json.loads(stream.getvalue().splitlines()[-1])
        self.assertEqual(summary["counts"]["repeated configurations skipped"], 1)
        self.assertEqual(summary["counts"]["incumbent duplicate emissions"], 2)

    def test_exact_probe_respects_budget(self):
        parent = self.trace[0]
        self.budget.solve_limit = 1
        self.engine.calculate_transfer_dv.side_effect = lambda *args: self.budget()
        self.assertIsNotNone(self.search.probe(parent, 1, 10, "expansion"))
        self.assertIsNotNone(self.search.probe(parent, 1, 10, "expansion"))
        with self.assertRaises(adaptive.SearchLimit):
            self.search.probe(parent, 1, 11, "expansion")

    def test_admitted_alternative_seeds_a_disjoint_window(self):
        args = control.parse_args(["--smoke", "--iterations", "2", "--window", "2:3", "--window", "5:6"])
        incumbent = self.trace[-1]
        original = control.route_arrays(incumbent)
        original["arrival_times"][3] -= 8
        trace, _ = adaptive.replay(original, self.engine)
        alternative = trace[-1]
        attempts = []

        def repair(seed, states, first, last, profile):
            attempts.append((seed, first, last))
            return [adaptive.Completion(alternative, trace[3])] if seed == incumbent else []

        with (patch.object(control, "CandidateLanes", return_value=self.selector),
              patch.object(adaptive.AdaptiveSearch, "repair_window", side_effect=repair),
              patch.object(adaptive, "widen", return_value=None),
              redirect_stdout(StringIO()) as stream):
            now = adaptive.time.perf_counter()
            adaptive.experiment(args, self.engine, self.budget, now + args.seconds, now,
                                self.trace, control.rank(incumbent)[0])
        self.assertEqual(attempts, [(incumbent, 2, 3), (alternative, 5, 6)])
        summary = json.loads(stream.getvalue().splitlines()[-1])
        self.assertEqual(summary["counts"]["archive admissions"], 1)
        self.assertEqual(summary["counts"]["combination attempts"], 1)

    def test_experiment_routes_record_through_validation_before_export(self):
        args = control.parse_args(["--iterations", "1", "--window", "2:3"])
        incumbent = self.trace[-1]
        winner = replace(incumbent, collected_materials=(9.4, 9.4, 9.4),
                         route=incumbent.route[:-1] + (replace(incumbent.route[-1], mining_days=16),))
        with (patch.object(control, "CandidateLanes", return_value=self.selector),
              patch.object(adaptive.AdaptiveSearch, "repair_window",
                           return_value=[adaptive.Completion(winner)]),
              patch.object(control, "verified_improvement", side_effect=ValueError("ESA rejected")),
              patch.object(control, "save_improvement") as save, redirect_stdout(StringIO())):
            now = adaptive.time.perf_counter()
            score = adaptive.experiment(args, self.engine, self.budget, now + args.seconds, now,
                                        self.trace, 8.86700662229325)
            self.assertEqual(score, 8.86700662229325)
            save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
