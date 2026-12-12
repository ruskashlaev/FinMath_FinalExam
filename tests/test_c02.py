"""Check the event windows and the experimental hedge cap."""

from types import SimpleNamespace
from unittest import TestCase

from src.agents.hedger import CallContract, OptionHedger
from src.market.environment import MarketState
from src.simulation.c02 import news_effect, roll_days, roll_effect, sale_effect


def day(spot=100., fundamental=100., *, roll=False, news=0.):
    return SimpleNamespace(spot_before=100., spot=spot, fundamental=fundamental,
                           option_roll=roll, fundamental_news_usd=news)


class EventWindowTests(TestCase):
    def test_sale_uses_only_five_closes_after_event(self):
        control = [day() for _ in range(8)]
        sale = [day(90), day(99), day(102), day(103), day(100), day(95), day(500), day()]
        self.assertAlmostEqual(sale_effect(control, sale, 0), .11)

    def test_news_uses_close_two_steps_after_event(self):
        control = [day() for _ in range(4)]
        news = [day(200., news=4.), day(160.), day(103.), day(90.)]
        self.assertAlmostEqual(news_effect(control, news, 0), .75)

    def test_roll_checks_burn_in_for_reference_date_too(self):
        control = [day() for _ in range(25)]
        control[11] = day(140, roll=True)
        control[12] = day(110)
        control[19] = day(125, roll=True)
        rolls = roll_days(control, burn_in=5)
        self.assertEqual(rolls, [19])
        self.assertAlmostEqual(roll_effect(control, rolls), .15)


class HedgeCapTests(TestCase):
    def test_cap_bounds_hedge_without_changing_client_position(self):
        state = MarketState(0, 100., 100., (.012, -.009) * 10)
        client = CallContract(100., 21)
        hedge = CallContract(130., 21)
        capped = OptionHedger('capped', 'DG', 100., 0., hedge_cap_multiple=2.)
        uncapped = OptionHedger('uncapped', 'DG', 100., 0.)
        capped.order(state, client, hedge)
        uncapped.order(state, client, hedge)
        self.assertEqual(capped.hedge_units, 200.)
        self.assertGreater(uncapped.hedge_units, 200.)
        self.assertEqual(capped.client_size, uncapped.client_size)

    def test_zero_hedge_gamma_leaves_a_delta_hedge(self):
        state = MarketState(0, 100., 100., (.012, -.009) * 10)
        client = CallContract(100., 21)
        hedge = CallContract(1e12, 21)
        capped = OptionHedger('capped', 'DG', 100., 0., hedge_cap_multiple=2.)
        delta = OptionHedger('delta', 'D', 100., 0.)
        self.assertEqual(hedge.quote(state, 0.).gamma, 0.)
        self.assertEqual(capped.order(state, client, hedge), delta.order(state, client))
        self.assertEqual(capped.hedge_units, 0.)
