"""Regression tests for C01 and its integration with the team's market."""

from dataclasses import replace
from math import exp, fsum, sqrt
from statistics import stdev
from unittest import TestCase

from src.market.environment import MarketState
from src.simulation.engine import RunParameters, run_simulation


class SimulationTests(TestCase):
    def setUp(self):
        self.initial = MarketState(0, 100., 100., (.012, -.009) * 10)
        self.params = RunParameters(steps=18, event_step=7, roll_days=5)

    def run_path(self, strategy='DG', scenario='control', seed=5, **options):
        return run_simulation(strategy, scenario, self.params, seed, self.initial, **options)

    def test_seed_reuses_noise_and_innovations_across_d_and_dg(self):
        control = self.run_path('D')
        self.assertEqual(control, self.run_path('D'))
        paired = self.run_path('DG', 'news')
        self.assertEqual([x.noise_order for x in control.daily], [x.noise_order for x in paired.daily])
        self.assertEqual([x.fundamental_innovation for x in control.daily],
                         [x.fundamental_innovation for x in paired.daily])
        self.assertNotEqual(control.daily, self.run_path('D', seed=12).daily)

    def test_sale_matches_control_before_event_and_adds_exact_order(self):
        control = self.run_path('DG', 'control')
        shocked = self.run_path('DG', 'sale')
        event = self.params.event_step
        self.assertEqual(shocked.daily[:event], control.daily[:event])
        self.assertEqual([x.step for x in shocked.daily if x.sale_event], [event])
        self.assertAlmostEqual(shocked.daily[event].log_return-control.daily[event].log_return,
                               -self.params.sale_shares/self.params.depth)
        self.assertEqual([x.fundamental for x in shocked.daily], [x.fundamental for x in control.daily])

    def test_news_is_visible_before_fundamentalists_submit_orders(self):
        control = self.run_path('D')
        shocked = self.run_path('D', 'news')
        event = self.params.event_step
        self.assertEqual(shocked.daily[:event], control.daily[:event])
        self.assertEqual([x.step for x in shocked.daily if x.news_event], [event])
        day, baseline = shocked.daily[event], control.daily[event]
        self.assertAlmostEqual(day.fundamental_order-baseline.fundamental_order,
                               40*self.params.fundamental_sensitivity*day.fundamental_news_usd/day.spot_before)
        self.assertAlmostEqual(day.fundamental, baseline.fundamental*(1+self.params.news_relative_change))
        self.assertEqual(day.external_order, 0.)

    def test_100_positions_clear_at_one_price_and_roll_after_opening(self):
        result = self.run_path()
        self.assertEqual(len(result.positions), self.params.steps*100)
        self.assertEqual([d.step for d in result.daily if d.option_opening], [0])
        self.assertEqual([d.step for d in result.daily if d.option_roll], [5, 10, 15])
        first = result.positions[:100]
        self.assertEqual(len({r.agent_id for r in first}), 100)
        self.assertEqual([sum(r.agent_id.startswith(group) for r in first)
                          for group in ('fundamental-', 'noise-', 'hedger-')], [40, 40, 20])
        day = result.daily[0]
        self.assertAlmostEqual(day.spot, day.spot_before*exp(fsum(r.filled_shares for r in first)/self.params.depth))
        for record in first:
            if record.agent_id.startswith('noise-'):
                self.assertAlmostEqual(record.cash, -record.filled_shares*day.spot)
        self.assertAlmostEqual(day.annual_volatility,
                               sqrt(252)*stdev(self.initial.recent_returns[1:]+(day.log_return,)))
        self.assertEqual(result.final_state.day, self.params.steps)

    def test_d_and_dg_start_with_the_same_client_book(self):
        delta, gamma = self.run_path('D'), self.run_path('DG')
        for run in (delta, gamma):
            self.assertEqual(run.daily[0].dealer_client_calls, -20*self.params.client_size)
        self.assertEqual(delta.daily[0].dealer_hedge_calls, 0.)
        self.assertGreater(gamma.daily[0].dealer_hedge_calls, 0.)
        no_positions = self.run_path(record_positions=False)
        self.assertEqual(no_positions.daily, gamma.daily)
        self.assertEqual(no_positions.positions, [])

    def test_scenario_rejects_event_outside_run(self):
        params = replace(self.params, steps=self.params.event_step)
        with self.assertRaisesRegex(ValueError, 'Event step'):
            run_simulation('DG', 'sale', params, 42, self.initial)

    def test_roll_replaces_both_calls_at_open(self):
        result = self.run_path()
        step = self.params.roll_days
        before = result.positions[step*100-1]
        after = result.positions[(step+1)*100-1]
        self.assertEqual(before.agent_id, after.agent_id)
        self.assertEqual(before.client_expires_on, step)
        self.assertEqual(after.client_expires_on, 2*step)
        self.assertEqual(after.hedge_expires_on, 2*step)
        self.assertEqual(after.client_strike, result.daily[step].spot_before)
        self.assertAlmostEqual(after.hedge_strike, after.client_strike*self.params.hedge_moneyness)
