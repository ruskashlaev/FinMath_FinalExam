"""Stock orders and portfolio updates for fundamental and noise traders.

Implementation prepared with assistance from OpenAI Codex (B02, 2026-12-08).
"""

from dataclasses import dataclass
from math import isfinite

from ..market.environment import Execution, MarketState


@dataclass
class StockTrader:
    agent_id: str
    shares: float = 0.0
    cash: float = 0.0

    def apply_execution(self, execution: Execution) -> None:
        if execution.agent_id != self.agent_id:
            raise ValueError("Execution belongs to another trader")

        self.shares += execution.shares
        self.cash -= execution.shares * execution.price


@dataclass
class FundamentalTrader(StockTrader):
    sensitivity: float = 1.0

    def __post_init__(self) -> None:
        if not isfinite(self.sensitivity) or self.sensitivity <= 0:
            raise ValueError("Sensitivity must be finite and positive")

    def order(self, state: MarketState) -> float:
        relative_gap = (state.fundamental - state.spot) / state.spot
        return self.sensitivity * relative_gap


class NoiseTrader(StockTrader):
    def order(self, noise_shares: float) -> float:
        if not isfinite(noise_shares):
            raise ValueError("Noise order must be finite")
        return noise_shares