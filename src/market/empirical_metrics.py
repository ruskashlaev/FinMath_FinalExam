"""Measure SPY daily returns over the 2015–2025 calibration period"""

import argparse
from math import sqrt
from pathlib import Path
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

import numpy as np
import pandas as pd

from .data_loader import prepare_prices

TRADING_DAYS = 252
VOLATILITY_WINDOW = 20
CALIBRATION_START = "2015-01-01"
CALIBRATION_END = "2025-12-31"


def log_returns(adjusted_close):
    """Label each close-to-close log return by its ending date"""
    return np.log(adjusted_close).diff().dropna()


def return_statistics(returns):
    daily_sd = returns.std(ddof=1)
    return {
        "first_return_date": returns.index[0].date(),
        "last_return_date": returns.index[-1].date(),
        "observations": len(returns),
        "mean_daily_log_return": returns.mean(),
        "daily_sd": daily_sd,
        "annualized_sd": daily_sd * sqrt(TRADING_DAYS),
        "excess_kurtosis": returns.kurt(),
    }


def autocorrelations(returns, max_lag=10):
    """Sample ACF with one full-window mean and denominator for all lags"""
    table = pd.DataFrame(index=pd.RangeIndex(1, max_lag + 1, name="lag"))
    series_by_name = {"returns": returns, "absolute_returns": returns.abs()}
    for name, series in series_by_name.items():
        centered = (series - series.mean()).to_numpy()
        total = np.dot(centered, centered)
        correlations = []
        for lag in table.index:
            if total == 0 or lag >= len(centered):
                correlations.append(np.nan)
            else:
                product = np.dot(centered[lag:], centered[:-lag])
                correlations.append(product / total)
        table[name] = correlations
    return table


def save_figure(prices, returns, acf, path):
    figure = Figure(figsize=(11, 7), layout="constrained")
    price_ax, hist_ax, vol_ax, acf_ax = figure.subplots(2, 2).flat
    first_date = prices.index[0].date()
    last_date = prices.index[-1].date()
    figure.suptitle(f"SPY daily observations | {first_date} to {last_date}")

    price_ax.plot(prices.index, prices, linewidth=1)
    price_ax.set(title="Adjusted close", ylabel="USD")
    hist_ax.hist(returns, bins=50)
    hist_ax.set(title="Daily log returns", ylabel="Trading days")
    hist_ax.xaxis.set_major_formatter(PercentFormatter(1))

    volatility = returns.rolling(VOLATILITY_WINDOW).std() * sqrt(TRADING_DAYS)
    vol_ax.plot(volatility.index, volatility, linewidth=1)
    vol_ax.set(title="20-day annualized volatility")
    vol_ax.yaxis.set_major_formatter(PercentFormatter(1))

    acf_ax.plot(acf.index, acf["returns"], "o-", label="Returns")
    acf_ax.plot(acf.index, acf["absolute_returns"], "s-", label="Absolute returns")
    acf_ax.axhline(0, color="grey", linewidth=0.8)
    acf_ax.set(title="Autocorrelation", xlabel="Lag (trading days)", xticks=acf.index)
    acf_ax.legend()
    figure.savefig(path, dpi=150)


def analyze(csv_path, output_dir, *, plots=True):
    quotes = prepare_prices(pd.read_csv(csv_path))
    prices = quotes.set_index("Date")["Adj Close"]
    prices.index = pd.to_datetime(prices.index)
    prices = prices.loc[CALIBRATION_START:CALIBRATION_END]
    returns = log_returns(prices)
    if len(returns) < VOLATILITY_WINDOW:
        raise ValueError("Too few daily returns in the calibration period.")

    summary = pd.DataFrame([return_statistics(returns)])
    acf = autocorrelations(returns)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "return_statistics.csv", index=False)
    acf.to_csv(output_dir / "autocorrelations.csv")
    if plots:
        save_figure(prices, returns, acf, output_dir / "calibration.png")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/spy_daily.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/empirical"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    summary = analyze(args.csv, args.output, plots=not args.tables_only)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
