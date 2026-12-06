"""Initialize the market from the last trading days of the calibration period."""

from pathlib import Path

import pandas as pd

from .data_loader import prepare_prices
from .empirical_metrics import CALIBRATION_END, CALIBRATION_START, VOLATILITY_WINDOW, log_returns
from .environment import MarketState


def load_initial_state(csv_path: Path = Path("data/spy_daily.csv")) -> MarketState:
    """Start with fundamental value equal to spot and no initial mispricing"""
    quotes = prepare_prices(pd.read_csv(csv_path)).set_index("Date")
    calibration = quotes.loc[CALIBRATION_START:CALIBRATION_END]
    history = calibration.tail(VOLATILITY_WINDOW + 1)
    if len(history) <= VOLATILITY_WINDOW:
        raise ValueError("Need 21 daily prices to initialize 20 daily returns")

    spot = float(history["Close"].iloc[-1])
    returns = log_returns(history["Adj Close"])
    return MarketState(day=0, spot=spot, fundamental=spot, recent_returns=tuple(returns))
