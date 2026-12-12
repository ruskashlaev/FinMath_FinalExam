"""Simulate one path in the team's market.

Prepared with assistance from OpenAI Codex (C01, 2026-12-08).
"""

from dataclasses import dataclass
from math import fsum, isfinite
from random import Random
from typing import Literal

from ..agents.hedger import CallContract, OptionHedger
from ..agents.traders import FundamentalTrader, NoiseTrader
from ..market.environment import MarketState, market_step

Strategy = Literal['D', 'DG']
Scenario = Literal['control', 'sale', 'news']

FUNDAMENTALISTS = 40
NOISE_TRADERS = 40
HEDGERS = 20


@dataclass(frozen=True)
class RunParameters:
    steps: int = 1500
    depth: float = 100_000.
    fundamental_sensitivity: float = 1_000.
    fundamental_sd: float = .0112
    noise_order_sd: float = 125.
    event_step: int = 750
    sale_shares: float = 2_000.
    news_relative_change: float = .01
    client_size: float = 100.
    roll_days: int = 21
    hedge_moneyness: float = 1.02
    rate: float = 0.

    def __post_init__(self) -> None:
        if any(type(value) is not int for value in (self.steps, self.roll_days, self.event_step)):
            raise ValueError('Steps, roll days and event step must be integers')
        if self.steps < 1 or self.roll_days < 1 or self.event_step < 0:
            raise ValueError('Steps and roll days must be positive and event step non-negative')
        positive = (self.depth, self.fundamental_sensitivity, self.sale_shares,
                    self.news_relative_change, self.client_size, self.hedge_moneyness)
        if not all(isfinite(value) and value > 0 for value in positive):
            raise ValueError('Depth, sensitivities, event magnitudes and sizes must be positive and finite')
        if self.hedge_moneyness == 1:
            raise ValueError('The hedge call needs a different strike')
        if not all(isfinite(value) and value >= 0
                   for value in (self.fundamental_sd, self.noise_order_sd)):
            raise ValueError('Shock scales must be finite and non-negative')
        if not isfinite(self.rate):
            raise ValueError('Rate must be finite')


@dataclass(frozen=True)
class DailyRecord:
    step: int
    day: int
    spot_before: float
    spot: float
    fundamental: float
    annual_volatility: float
    log_return: float
    fundamental_innovation: float
    fundamental_news_usd: float
    fundamental_order: float
    noise_order: float
    hedger_order: float
    external_order: float
    dealer_shares: float
    dealer_client_calls: float
    dealer_hedge_calls: float
    option_opening: bool
    option_roll: bool
    sale_event: bool
    news_event: bool


@dataclass(frozen=True)
class PositionRecord:
    day: int
    agent_id: str
    filled_shares: float
    shares: float
    cash: float
    client_calls: float
    client_strike: float | None
    client_expires_on: int | None
    hedge_calls: float
    hedge_strike: float | None
    hedge_expires_on: int | None
    equity: float


@dataclass(frozen=True)
class RunResult:
    daily: list[DailyRecord]
    positions: list[PositionRecord]
    final_state: MarketState


def run_simulation(strategy: Strategy, scenario: Scenario, params: RunParameters, seed: int,
                   initial_state: MarketState, *, record_positions: bool = True,
                   hedge_cap_multiple: float | None = None) -> RunResult:
    """Run 100 agents. Use the same seed to compare paths with the same shocks."""
    if strategy not in ('D', 'DG') or scenario not in ('control', 'sale', 'news'):
        raise ValueError('Expected D or DG and control, sale or news')
    if scenario != 'control' and params.event_step >= params.steps:
        raise ValueError('Event step must fall within the simulation')
    if len(initial_state.recent_returns) != 20 or not all(map(isfinite, initial_state.recent_returns)):
        raise ValueError('The initial state needs 20 finite daily log returns')

    fundamentalists = [
        FundamentalTrader(f'fundamental-{i:02}', sensitivity=params.fundamental_sensitivity)
        for i in range(FUNDAMENTALISTS)
    ]
    noise_traders = [NoiseTrader(f'noise-{i:02}') for i in range(NOISE_TRADERS)]
    hedgers = [
        OptionHedger(f'hedger-{i:02}', strategy, params.client_size, params.rate,
                     hedge_cap_multiple=hedge_cap_multiple)
        for i in range(HEDGERS)
    ]
    agents = {agent.agent_id: agent for agent in [*fundamentalists, *noise_traders, *hedgers]}
    hedgers_by_id = {agent.agent_id: agent for agent in hedgers}
    rng = Random(seed)
    daily = []
    positions = []
    state = initial_state
    client = hedge = None

    for step in range(params.steps):
        # News changes the value before agents place orders. A sale goes into clearing.
        event_step = step == params.event_step
        sale_event = event_step and scenario == 'sale'
        news_event = event_step and scenario == 'news'
        external_order = -params.sale_shares if sale_event else 0.0
        news_usd = 0.0
        if news_event:
            news_usd = state.fundamental * params.news_relative_change
            state = state.apply_news(params.news_relative_change)

        opening = step == 0
        roll = client is not None and state.day == client.expiry_day
        if opening or roll:
            expiry_day = state.day + params.roll_days
            client = CallContract(state.spot, expiry_day)
            if strategy == 'DG':
                hedge = CallContract(state.spot * params.hedge_moneyness, expiry_day)

        fundamental_orders = {agent.agent_id: agent.order(state) for agent in fundamentalists}
        noise_orders = {}
        for agent in noise_traders:
            shares = rng.gauss(0.0, params.noise_order_sd)
            noise_orders[agent.agent_id] = agent.order(shares)
        hedge_orders = {agent.agent_id: agent.order(state, client, hedge) for agent in hedgers}
        orders = {**fundamental_orders, **noise_orders, **hedge_orders}
        fundamental_return = rng.gauss(0.0, params.fundamental_sd)
        next_state, fills = market_step(
            state, orders, params.depth, external_order=external_order,
            fundamental_log_return=fundamental_return,
        )

        if record_positions:
            client_price = client.quote(next_state, params.rate).price
            hedge_price = hedge.quote(next_state, params.rate).price if hedge is not None else 0.0

        for fill in fills:
            agent = agents[fill.agent_id]
            agent.apply_execution(fill)
            if not record_positions:
                continue

            hedger = hedgers_by_id.get(fill.agent_id)
            client_calls = -hedger.client_size if hedger is not None else 0.0
            hedge_calls = hedger.hedge_units if hedger is not None else 0.0
            holds_hedge = hedger is not None and hedge is not None
            equity = agent.cash + agent.shares * next_state.spot
            equity += client_calls * client_price + hedge_calls * hedge_price
            positions.append(PositionRecord(
                day=next_state.day, agent_id=agent.agent_id, filled_shares=fill.shares,
                shares=agent.shares, cash=agent.cash, client_calls=client_calls,
                client_strike=client.strike if hedger is not None else None,
                client_expires_on=client.expiry_day if hedger is not None else None,
                hedge_calls=hedge_calls, hedge_strike=hedge.strike if holds_hedge else None,
                hedge_expires_on=hedge.expiry_day if holds_hedge else None,
                equity=equity,
            ))

        daily.append(DailyRecord(
            step=step, day=next_state.day, spot_before=state.spot, spot=next_state.spot,
            fundamental=next_state.fundamental, annual_volatility=next_state.annual_volatility,
            log_return=next_state.recent_returns[-1], fundamental_innovation=fundamental_return,
            fundamental_news_usd=news_usd, fundamental_order=fsum(fundamental_orders.values()),
            noise_order=fsum(noise_orders.values()), hedger_order=fsum(hedge_orders.values()),
            external_order=external_order, dealer_shares=fsum(agent.shares for agent in hedgers),
            dealer_client_calls=-fsum(agent.client_size for agent in hedgers),
            dealer_hedge_calls=fsum(agent.hedge_units for agent in hedgers),
            option_opening=opening, option_roll=roll, sale_event=sale_event, news_event=news_event,
        ))
        state = next_state
    return RunResult(daily, positions, state)
