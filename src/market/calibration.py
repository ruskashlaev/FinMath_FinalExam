"""Fit three market parameters to SPY returns and check six statistics in 2026."""

# The calibration improvements were proposed and implemented with help from ChatGPT.

import argparse
import json
from dataclasses import asdict
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from ..simulation.engine import RunParameters, run_simulation
from .data_loader import prepare_prices
from .empirical_metrics import CALIBRATION_END, CALIBRATION_START, autocorrelations, log_returns
from .initial_state import load_initial_state

CALIBRATION_SEEDS = range(1000, 1030)
VALIDATION_SEEDS = range(20_260_000, 20_260_030)
BURN_IN = 500
TARGETS = ["daily_sd", "return_acf1", "abs_acf1"]
PARAMETERS = ["depth", "fundamental_sensitivity", "fundamental_sd"]


def metrics(returns):
    acf = autocorrelations(returns, max_lag=5)
    return {
        "daily_sd": returns.std(),
        "return_acf1": acf.loc[1, "returns"],
        "abs_acf1": acf.loc[1, "absolute_returns"],
        "abs_acf5": acf.loc[5, "absolute_returns"],
        "excess_kurtosis": returns.kurt(),
        "abs_q99": returns.abs().quantile(0.99),
    }


def settings(shock_sd):
    for depth in range(60_000, 140_001, 10_000):
        yield depth, 1000, shock_sd
    for sensitivity in (500, 2000, 3000):
        for depth in (90_000, 100_000, 120_000, 140_000):
            yield depth, sensitivity, shock_sd
    for depth, sensitivity in [(100_000, 2000), (120_000, 3000), (140_000, 3000)]:
        for fraction in (0.50, 0.75):
            yield depth, sensitivity, round(shock_sd * fraction, 6)


def simulate(state, params, seed, length=None):
    run = run_simulation("D", "control", params, seed, state, record_positions=False)
    returns = pd.Series([day.log_return for day in run.daily[BURN_IN:]])
    if length is not None and length > len(returns):
        raise ValueError("The simulation is shorter than the validation period")
    return {"seed": seed, **metrics(returns.iloc[:length])}


def calibrate(pool, state, training):
    observed = pd.Series(metrics(training))[TARGETS]
    # Scale each error by the variation of that statistic across SPY calendar years.
    annual = [metrics(group) for _, group in training.groupby(training.index.str[:4])]
    scales = pd.DataFrame(annual)[TARGETS].std()
    runs = []
    for depth, sensitivity, sd in settings(round(float(training.std()), 4)):
        params = RunParameters(depth=depth, fundamental_sensitivity=sensitivity, fundamental_sd=sd)
        jobs = [(state, params, seed) for seed in CALIBRATION_SEEDS]
        sample = pd.DataFrame(pool.starmap(simulate, jobs))
        runs.append(sample.assign(depth=depth, fundamental_sensitivity=sensitivity, fundamental_sd=sd))
        print(f"Completed depth={depth}, sensitivity={sensitivity}, shock SD={sd}", flush=True)

    runs = pd.concat(runs, ignore_index=True)
    grid = runs.groupby(PARAMETERS)[TARGETS].mean()
    errors = (grid - observed) / scales
    grid["distance"] = errors.pow(2).sum(axis=1, skipna=False)
    depth, sensitivity, sd = grid["distance"].idxmin()
    best = RunParameters(depth=int(depth), fundamental_sensitivity=int(sensitivity), fundamental_sd=float(sd))
    return best, grid, runs


def validate(pool, state, params, holdout):
    jobs = [(state, params, seed, len(holdout)) for seed in VALIDATION_SEEDS]
    runs = pd.DataFrame(pool.starmap(simulate, jobs)).set_index("seed")
    summary = pd.DataFrame(metrics(holdout), index=["spy"]).T
    summary["simulated_mean"] = runs.mean()
    summary["p05"] = runs.quantile(0.05)
    summary["p95"] = runs.quantile(0.95)
    summary["in_range"] = summary["spy"].between(summary["p05"], summary["p95"])
    summary["absolute_error"] = (summary["simulated_mean"] - summary["spy"]).abs()
    return summary, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/spy_daily.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/calibration"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    prices = prepare_prices(pd.read_csv(args.csv)).set_index("Date")["Adj Close"]
    state = load_initial_state(args.csv)
    returns = log_returns(prices.loc[CALIBRATION_START:])
    training = returns.loc[:CALIBRATION_END]
    holdout = returns.loc["2026-01-01":"2026-11-30"]
    if len(holdout) < 6:
        raise ValueError("Lag-five validation needs at least six returns")

    with get_context("spawn").Pool(2) as pool:
        params, grid, runs = calibrate(pool, state, training)
        grid.to_csv(args.output / "grid.csv")
        runs.to_csv(args.output / "calibration_runs.csv", index=False)
        config = json.dumps(asdict(params), indent=2)
        (args.output / "baseline.json").write_text(config + "\n", encoding="utf-8")
        summary, runs = validate(pool, state, params, holdout)

    runs.to_csv(args.output / "validation_runs.csv")
    summary.to_csv(args.output / "validation_summary.csv", index_label="metric")
    print(config)
    print(summary.to_string())


if __name__ == "__main__":
    main()
