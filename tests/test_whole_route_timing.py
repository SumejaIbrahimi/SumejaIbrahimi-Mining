"""Exercise the timing model and real route transitions with stubbed Lambert costs."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import whole_route_timing as timing
from tests.test_anchored_two_stop_search import load_route_helpers


class WholeRouteTimingTests(unittest.TestCase):
    def setUp(self):
        beam = load_route_helpers()
        self.initial = beam.BeamState(0, 1, 10000, (0.0, 0.0, 0.0), frozenset({0}),
                                      (beam.RouteStop(0, 0, 1),))
        self.ids = [1, 2, 3, 4]
        self.engine = SimpleNamespace(
            udp=SimpleNamespace(asteroid_materials_types=[0, 0, 3, 1, 2],
                                asteroid_masses=[0, 0.2, 1, 0.2, 0.5]),
            apply_candidate=beam.apply_candidate,
            calculate_transfer_dv=Mock(return_value=6000),
            validate_route=Mock(return_value=0.2),
        )
        self.schedule = ([12, 38, 87, 123], [6, 30, 6, 15])
        self.totals = (0.2, 0.2, 0.5)
        # Controlled burns leave low fuel on landing and refill to the tank cap.
        self.burns = [6000, 3500, 3000, 6000]
        self.seed, self.landing = timing.replay(
            self.engine, self.initial, self.ids, *self.schedule, self.burns,
        )

    def test_fractional_validation_preserves_sequence_and_checks_every_material(self):
        self.engine.calculate_transfer_dv.side_effect = self.burns * 2
        arrivals = [day - 0.25 for day in self.schedule[0]]
        states, landing, score = timing.validate(
            self.engine, self.initial, self.ids, (arrivals, self.schedule[1]), self.totals, 1000,
        )
        self.assertEqual([stop.asteroid_id for stop in states[-1].route], [0, *self.ids])
        self.assertEqual(states[-1].current_day, 137.75)
        self.assertEqual(states[-1].collected_materials, self.totals)
        self.assertEqual(min(landing), 500)
        self.assertEqual(states[2].remaining_dv, 10000)
        self.assertEqual(score, 0.2)
        self.engine.validate_route.assert_called_once_with(states[-1], require_full_route=True)
        with self.assertRaisesRegex(ValueError, "Fresh replay"):
            timing.validate(self.engine, self.initial, self.ids,
                            (arrivals, [6, 30, 6, 14.75]), self.totals, 0)
        self.engine.validate_route.assert_called_once()

    def test_fuel_required_before_refill_and_terminal_floor_is_enforced(self):
        self.assertIsNone(timing.replay(self.engine, self.initial, self.ids,
                                      *self.schedule, [6000, 4001, 3000, 6000]))
        self.assertFalse(timing.preserves(self.seed[-1], self.totals, 1001))
        self.assertTrue(timing.preserves(self.seed[-1], self.totals, 1000))

    def test_local_jacobian_matches_finite_difference(self):
        self.engine.calculate_transfer_dv.side_effect = (
            lambda source, target, departure, arrival: self.burns[target - 1] + 2*arrival - departure
        )
        problem = timing.TimingProblem(np, self.engine, self.seed, self.totals, 0)
        x = problem.x0
        jac = problem.jacobian(x)
        step = 1e-4
        base = problem.margins(x)
        numeric = np.column_stack([(problem.margins(x + delta) - base) / step
                                   for delta in np.eye(len(x)) * step])
        np.testing.assert_allclose(jac, numeric, atol=1e-7)

    def test_budget_cutoff_retains_best_exactly_feasible_trial(self):
        costs = Mock(side_effect=lambda source, target, departure, arrival: self.burns[target - 1])
        budget = timing.Budget(costs, math.inf)
        self.engine.calculate_transfer_dv = budget

        def minimize(objective, x0, *, constraints, **kwargs):
            x = x0.copy()
            x[:4] -= 0.25
            constraints["fun"](x)
            constraints["jac"](x)  # Requires a fifth call and must hit the allowance.

        with patch("builtins.print") as output:
            problem, reason, counts = timing.optimize(
                np, minimize, self.engine, self.seed, self.totals, 1000, budget, 4,
                label="B", baseline_day=138, seed_landing=self.landing,
            )
        self.assertIn("allowance exhausted", reason)
        self.assertEqual(costs.call_count, budget.solves)
        self.assertEqual(budget.solves, 4)
        self.assertEqual(problem.best[0][-1], 122.75)
        self.assertEqual(counts, dict(iterations=0, jacobians=0, constraints=1,
                                     lambert_calls=4, cache_hits=1, improvements=1))
        self.assertEqual(len(output.call_args_list), 6)
        for percent, call in zip(timing.CHECKPOINTS, output.call_args_list, strict=True):
            self.assertIn(f"{percent}% checkpoint", call.args[0])
            self.assertIn("best exact-feasible finish 137.75000000", call.args[0])

    def test_budget_option_and_allocations_reserve_diagnostics_and_validation(self):
        self.assertEqual(timing.parse_args([]).solves, 5000)
        total = timing.parse_args(["--solves", "50000"]).solves
        self.assertEqual(total, 50000)
        for limit in (5000, total):
            b, c = timing.search_allowances(limit)
            self.assertEqual(timing.BASELINE_CALLS + 3 * timing.REPLAY_AND_VALIDATE
                             + 2 * timing.LEGS + b + c, limit)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            timing.parse_args(["--solves", str(timing.RESERVED_CALLS)])

    def test_completed_evaluation_and_major_iteration_counters(self):
        costs = Mock(side_effect=lambda source, target, departure, arrival: self.burns[target - 1])
        budget = timing.Budget(costs, math.inf)
        self.engine.calculate_transfer_dv = budget

        def minimize(objective, x0, *, constraints, callback, **kwargs):
            constraints["fun"](x0)
            constraints["jac"](x0)
            callback(x0)
            return SimpleNamespace(x=x0, success=False, status=9, message="Iteration limit reached")

        with patch("builtins.print"):
            _, reason, counts = timing.optimize(
                np, minimize, self.engine, self.seed, self.totals, 1000, budget, 20,
                label="B", baseline_day=138, seed_landing=self.landing,
            )
        self.assertIn("iteration limit", reason)
        self.assertEqual(counts, dict(iterations=1, jacobians=1, constraints=2,
                                     lambert_calls=11, cache_hits=8, improvements=0))

    def test_rejected_diagnosis_stops_at_first_fuel_failure_and_reserves_validation(self):
        problem = timing.TimingProblem(np, self.engine, self.seed, self.totals, 0)
        self.engine.calculate_transfer_dv.side_effect = [6000, 4001, *self.burns[2:]]
        x = problem.x0.copy()
        x[:4] -= 0.25
        problem.margins(x)
        self.assertEqual(problem.rejected_finish, 137.75)
        self.assertEqual(problem.finish, 138)

        costs = Mock(side_effect=[6000, 4001])
        budget = timing.Budget(costs, math.inf)
        budget.solves = 50000 - timing.REPLAY_AND_VALIDATE - 2
        self.engine.calculate_transfer_dv = budget
        message = timing.diagnose_rejected(problem, budget, 50000)
        self.assertIn("asteroid 2", message)
        self.assertIn("landing fuel shortfall 1.000000000", message)
        self.assertEqual(costs.call_count, 2)
        self.assertEqual(budget.solves, 50000 - timing.REPLAY_AND_VALIDATE)
        with self.assertRaises(timing.SearchLimit):
            budget()

    def test_rejected_diagnosis_reports_material_shortfall_after_feasible_legs(self):
        self.engine.calculate_transfer_dv.side_effect = self.burns
        problem = timing.TimingProblem(np, self.engine, self.seed, self.totals, 0)
        problem.rejected = (self.schedule[0], [6, 30, 6, 14.75])
        budget = timing.Budget(self.engine.calculate_transfer_dv, math.inf)
        self.engine.calculate_transfer_dv = budget
        message = timing.diagnose_rejected(problem, budget, 50000)
        self.assertIn("material shortfall: nickel", message)
        self.assertEqual(budget.solves, len(self.ids))

    def test_optional_repair_leaves_base_budget_and_default_unchanged(self):
        self.assertFalse(timing.parse_args([]).repair)
        args = timing.parse_args(["--solves", "50000", "--repair"])
        self.assertTrue(args.repair)
        self.assertEqual(sum(timing.search_allowances(args.solves)) + timing.RESERVED_CALLS, 50000)

    def test_final_arrival_repair_refines_and_keeps_mining_and_prefix_fixed(self):
        anchor = self.seed, self.landing, 0.2
        arrivals = [*self.schedule[0][:-1], 122.5]
        stays = self.schedule[1]
        self.engine.calculate_transfer_dv.side_effect = (
            lambda source, target, departure, arrival:
            (9001 if arrival < 122.54 else 6000) if target == 4 else self.burns[target - 1]
        )
        schedule, method = timing.find_c_repair(
            self.engine, self.initial, self.ids, (arrivals, stays), self.totals, anchor,
        )
        self.assertEqual(method, "final arrival refinement")
        self.assertEqual(schedule[0][:-1], arrivals[:-1])
        self.assertEqual(schedule[1], stays)
        self.assertGreaterEqual(schedule[0][-1], 122.54)
        self.assertLess(schedule[0][-1], 122.541)
        calls = self.engine.calculate_transfer_dv.call_args_list
        self.assertEqual(sum(call.args[1] != 4 for call in calls), 3)
        result = timing.validate(self.engine, self.initial, self.ids, schedule, self.totals, 0)
        self.engine.validate_route.assert_called_once_with(result[0][-1], require_full_route=True)

    def test_repair_budget_reserves_two_validations_and_b_uses_original_schedule(self):
        baseline = self.seed, self.landing, 0.2
        budget = timing.Budget(Mock(), math.inf)
        budget.solves = 50000
        rejected = {"B": self.schedule, "C": self.schedule}

        def validate(engine, initial, ids, schedule, totals, floor):
            self.assertIs(schedule, self.schedule)
            self.assertEqual(floor, 0)
            for _ in range(timing.REPLAY_AND_VALIDATE):
                budget()
            return baseline

        def search(*args):
            with self.assertRaises(timing.SearchLimit):
                for _ in range(timing.REPAIR_CALLS):
                    budget()
            return self.schedule, "final arrival"

        with (patch.object(timing, "validate", side_effect=validate) as verify,
              patch.object(timing, "find_c_repair", side_effect=search),
              patch("builtins.print")):
            repairs = timing.repair_rejections(
                self.engine, baseline, baseline, self.ids, self.totals, rejected, budget,
            )
        self.assertEqual(repairs, {"B": baseline, "C": baseline})
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(budget.solves, 51000)


if __name__ == "__main__":
    unittest.main()
