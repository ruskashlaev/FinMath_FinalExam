"""One trading day in the simulated stock market"""

from dataclasses import dataclass, replace
from math import exp, fsum, isfinite, sqrt
from statistics import stdev


@dataclass(frozen=True)
class MarketState:
    day: int
    spot: float
    fundamental: float
    recent_returns: tuple[float, ...]

    def __post_init__(self):
        if self.day == 0 and len(self.recent_returns) != 20:
            raise ValueError("Start the market with 20 daily log returns")
        for price in (self.spot, self.fundamental):
            if not isfinite(price) or price <= 0:
                raise ValueError("Market prices must be finite and positive")

    @property
    def annual_volatility(self):
        return stdev(self.recent_returns) * sqrt(252)

    def apply_news(self, relative_change):
        """Apply a fundamental news event before agents submit orders"""
        return replace(self, fundamental=self.fundamental * (1 + relative_change))


@dataclass(frozen=True)
class Execution:
    agent_id: str
    shares: float
    price: float


def market_step(state, orders, depth, *, external_order=0.0, fundamental_log_return=0.0):
    """Fill signed orders by agent ID. Depth and external order are in shares"""
    if not isfinite(depth) or depth <= 0:
        raise ValueError("Market depth must be finite and positive")

    net_shares = fsum([*orders.values(), external_order])
    stock_log_return = net_shares / depth
    next_spot = state.spot * exp(stock_log_return)
    next_fundamental = state.fundamental * exp(fundamental_log_return)
    recent_returns = state.recent_returns[1:] + (stock_log_return,)
    next_state = MarketState(state.day + 1, next_spot, next_fundamental, recent_returns)

    executions = []
    for agent_id, shares in orders.items():
        executions.append(Execution(agent_id, shares, next_spot))
    return next_state, executions
