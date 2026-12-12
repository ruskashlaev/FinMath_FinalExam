"""Delta and delta-gamma hedgers. Prepared with OpenAI Codex (B03)."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Optional

from ..market.environment import MarketState
from .options import CallQuote, price_call
from .traders import StockTrader


@dataclass(frozen=True)
class CallContract:
    strike: float
    expiry_day: int

    @lru_cache(maxsize=128)
    def quote(self, state: MarketState, rate: float) -> CallQuote:
        years = (self.expiry_day - state.day) / 252
        return price_call(state.spot, self.strike, years, rate, state.annual_volatility)


class OptionHedger(StockTrader):
    def __init__(
        self,
        agent_id: str,
        strategy: str,
        client_size: float,
        rate: float,
        cash: float = 0.0,
        *,
        hedge_cap_multiple: Optional[float] = None,
    ):
        super().__init__(agent_id=agent_id, cash=cash)

        if strategy not in ("D", "DG"):
            raise ValueError("Strategy must be D or DG")
        if not isfinite(client_size) or client_size <= 0:
            raise ValueError("Client position size must be finite and positive")

        if hedge_cap_multiple is not None and (
            not isfinite(hedge_cap_multiple) or hedge_cap_multiple <= 0
        ):
            raise ValueError("Hedge cap multiple must be finite and positive")

        self.strategy = strategy
        self.hedge_cap = None if hedge_cap_multiple is None else client_size * hedge_cap_multiple
        if self.hedge_cap is not None and not isfinite(self.hedge_cap):
            raise ValueError("Hedge cap must be finite")
        self.client_size = client_size  # Number of calls sold to the client.
        self.rate = rate
        self.client_call = None
        self.hedge_call = None
        self.hedge_units = 0.0

    def order(
        self,
        state: MarketState,
        client: CallContract,
        hedge: Optional[CallContract] = None,
    ) -> float:
        """Book option trades at today's model prices and return the stock order."""
        if client.expiry_day <= state.day:
            raise ValueError("Supply the new client call on the roll date")

        client_quote = client.quote(state, self.rate)
        cash_change = 0.0

        # On replacement, buy back the old client call and sell the new one.
        if client != self.client_call:
            if self.client_call is not None:
                old_price = self.client_call.quote(state, self.rate).price
                cash_change -= self.client_size * old_price
            cash_change += self.client_size * client_quote.price

        target_shares = self.client_size * client_quote.delta
        target_units = 0.0

        if self.strategy == "DG":
            if hedge is None or hedge == client or hedge.expiry_day <= state.day:
                raise ValueError("DG needs a distinct, unexpired hedging call")

            hedge_quote = hedge.quote(state, self.rate)

            # Offset the short client gamma with the second call.
            if client_quote.gamma > 0:
                if hedge_quote.gamma > 0:
                    gamma_needed = self.client_size * client_quote.gamma
                    if self.hedge_cap is not None and gamma_needed >= self.hedge_cap * hedge_quote.gamma:
                        target_units = self.hedge_cap
                    else:
                        target_units = gamma_needed / hedge_quote.gamma
                elif self.hedge_cap is None:
                    raise ValueError("Hedging call has zero gamma")

            # The second call already supplies part of the required delta.
            target_shares -= target_units * hedge_quote.delta

            old_units = self.hedge_units
            if hedge != self.hedge_call and self.hedge_call is not None:
                old_price = self.hedge_call.quote(state, self.rate).price
                cash_change += old_units * old_price
                old_units = 0.0

            cash_change -= (target_units - old_units) * hedge_quote.price

        stock_order = target_shares - self.shares
        new_cash = self.cash + cash_change
        if not all(isfinite(x) for x in (target_units, stock_order, new_cash)):
            raise ValueError("Non-finite hedge position or cash balance")

        self.cash = new_cash
        self.client_call = client
        self.hedge_call = hedge if self.strategy == "DG" else None
        self.hedge_units = target_units
        return stock_order