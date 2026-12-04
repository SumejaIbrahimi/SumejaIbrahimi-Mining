"""Exercise the timing model and real route transitions with stubbed Lambert costs."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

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
        self.seed, _ = timing.replay(self.engine, self.initial, self.ids, *self.schedule, self.burns)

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

        schedule, reason, _ = timing.optimize(np, minimize, self.engine, self.seed, self.totals,
                                             1000, budget, 4)
        self.assertIn("allowance exhausted", reason)
        self.assertEqual(costs.call_count, budget.solves)
        self.assertEqual(budget.solves, 4)
        self.assertEqual(schedule[0][-1], 122.75)
        self.assertEqual(timing.BASELINE_CALLS + 3 * timing.REPLAY_AND_VALIDATE
                         + timing.SEARCH_B + timing.SEARCH_C, timing.TOTAL_CALLS)


if __name__ == "__main__":
    unittest.main()
