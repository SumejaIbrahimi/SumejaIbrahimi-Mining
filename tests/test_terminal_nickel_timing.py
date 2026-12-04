"""Check the timing comparison with real route transitions and stubbed transfers."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from experiments import terminal_nickel_timing as experiment
from tests.test_anchored_two_stop_search import load_route_helpers


class TerminalNickelTimingTests(unittest.TestCase):
    def test_grid_and_stay_respect_deadline_and_deposit(self):
        integer = tuple(experiment.arrival_grid(1804, 1805, 1))
        fractional = tuple(experiment.arrival_grid(1804, 1805, 4))
        self.assertEqual(fractional, (1804, 1804.25, 1804.5, 1804.75, 1805))
        self.assertEqual(integer, fractional[::4])
        self.assertEqual(experiment.terminal_stay(1804.25, 0.9, 4), 22.75)
        self.assertEqual(experiment.terminal_stay(1799, 0.751, 4), 22.75)
        self.assertEqual(experiment.terminal_stay(1799, 0.751, 1), 23)
        self.assertIsNone(experiment.terminal_stay(1826.25, 0.9, 4))

    def test_shortlist_filters_and_breaks_geometry_ties_by_id(self):
        def orbit(position):
            return SimpleNamespace(eph=lambda _: ((position, 0, 0), (0, 0, 0)))

        engine = SimpleNamespace(
            udp=SimpleNamespace(
                asteroids=[orbit(x) for x in (0, 0, 0, 0, 5, 5, 7)],
                asteroid_materials_types=[1, 2, 2, 1, 2, 2, 2],
                asteroid_masses=[1, 1, experiment.PROTECTED_DEPOSIT, 1, 0.9, 1, 1],
            ),
            pk=SimpleNamespace(DAY2SEC=86400),
            esa={"T_START": SimpleNamespace(mjd2000=0)},
        )
        incumbent = SimpleNamespace(visited_asteroids={0, 1})
        prefix = SimpleNamespace(current_id=0, current_day=1788)
        self.assertEqual(experiment.shortlist(engine, incumbent, prefix, 1804), [4, 5, 6])

    def test_fractional_win_keeps_prefix_and_rejects_unaffordable_earlier_leg(self):
        beam = load_route_helpers()
        route = (beam.RouteStop(0, 1780, 8),)
        prefix = beam.BeamState(0, 1788, 100, (9, 9, 8.1), frozenset({0}), route)
        transfer = Mock(side_effect=lambda source, target, departure, arrival:
                        75 if arrival in (1804.25, 1805) else 101)
        engine = SimpleNamespace(
            udp=SimpleNamespace(asteroid_masses=[1, 0.9], asteroid_materials_types=[1, 2]),
            calculate_transfer_dv=transfer,
            apply_candidate=beam.apply_candidate,
        )
        integer = experiment.best_trial(engine, prefix, [1], 1804, 1805, 1)
        fractional = experiment.best_trial(engine, prefix, [1], 1804, 1805, 4)
        self.assertEqual(transfer.call_count, 7)
        transfer.assert_any_call(0, 1, 1788, 1804.25)
        self.assertEqual(integer.route[-1], beam.RouteStop(1, 1805, 22))
        self.assertEqual(fractional.route, route + (beam.RouteStop(1, 1804.25, 22.75),))
        self.assertEqual(fractional.current_day, 1827)
        self.assertEqual(fractional.remaining_dv, 25)
        self.assertAlmostEqual(min(fractional.collected_materials)
                               - min(integer.collected_materials), 0.75 / 30)


    def test_reported_winner_requires_full_official_validation(self):
        winner = SimpleNamespace(
            route=[SimpleNamespace(asteroid_id=1, arrival_day=1804.25, mining_days=22.75)],
            current_day=1827, remaining_dv=25, collected_materials=(9, 9, 8.9),
        )
        engine = SimpleNamespace(validate_route=Mock(return_value=8.9))
        with patch.object(experiment, "best_trial", return_value=winner), patch("builtins.print"):
            score = experiment.compare_grid(
                engine, SimpleNamespace(solves=0), None, [1], (1804, 1805), 4,
            )
        engine.validate_route.assert_called_once_with(winner, require_full_route=True)
        self.assertEqual(score, 8.9)


if __name__ == "__main__":
    unittest.main()
