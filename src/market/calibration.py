"""Calibrate market depth on SPY and validate volatility clustering out of sample."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ..simulation.engine import RunParameters, run_simulation
from .data_loader import prepare_prices
from .empirical_metrics import CALIBRATION_END, CALIBRATION_START, autocorrelations, log_returns
from .initial_state import load_initial_state

DEPTHS = range(60_000, 140_001, 10_000)
CALIBRATION_SEEDS = range(1000, 1030)
VALIDATION_SEEDS = range(2000, 2030)
BURN_IN = 500


def baseline_returns(initial_state, params, seed):
    run = run_simulation("D", "control", params, seed, initial_state, record_positions=False)
    return pd.Series([day.log_return for day in run.daily[BURN_IN:]])


def calibrate(initial_state, target_sd):
    rows = []
    for depth in DEPTHS:
        params = RunParameters(depth=depth)
        for seed in CALIBRATION_SEEDS:
            returns = baseline_returns(initial_state, params, seed)
            rows.append({"depth": depth, "seed": seed, "daily_sd": returns.std(ddof=1)})
        print(f"Completed calibration at depth {depth}", flush=True)

    runs = pd.DataFrame(rows)
    grid = runs.groupby("depth")["daily_sd"].mean().rename("mean_daily_sd").to_frame()
    grid["spy_daily_sd"] = target_sd
    grid["absolute_error"] = (grid["mean_daily_sd"] - target_sd).abs()
    selected_depth = int(grid["absolute_error"].idxmin())
    return selected_depth, grid, runs


def lag_one_absolute_acf(returns):
    return float(autocorrelations(returns, max_lag=1).loc[1, "absolute_returns"])


def validate(initial_state, params, holdout):
    rows = []
    for seed in VALIDATION_SEEDS:
        returns = baseline_returns(initial_state, params, seed)
        if len(returns) < len(holdout):
            raise ValueError("The simulation is shorter than the validation period")
        acf = lag_one_absolute_acf(returns.iloc[:len(holdout)])
        rows.append({"seed": seed, "absolute_return_acf_lag1": acf})

    runs = pd.DataFrame(rows)
    estimates = runs["absolute_return_acf_lag1"]
    observed = lag_one_absolute_acf(holdout)
    if estimates.isna().any() or pd.isna(observed):
        raise ValueError("Lag-one autocorrelation is undefined for a validation series")
    mean_acf = float(estimates.mean())
    summary = {
        "first_return_date": holdout.index[0],
        "last_return_date": holdout.index[-1],
        "returns_per_series": len(holdout),
        "replications": len(runs),
        "spy_acf": observed,
        "mean_simulated_acf": mean_acf,
        "simulated_p05": float(estimates.quantile(0.05)),
        "simulated_p95": float(estimates.quantile(0.95)),
        "both_positive": observed > 0 and mean_acf > 0,
    }
    return summary, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("data/spy_daily.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/calibration"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    prices = prepare_prices(pd.read_csv(args.csv)).set_index("Date")["Adj Close"]
    initial_state = load_initial_state(args.csv)
    training = log_returns(prices.loc[CALIBRATION_START:CALIBRATION_END])
    depth, grid, runs = calibrate(initial_state, training.std(ddof=1))
    params = RunParameters(depth=depth)
    grid.to_csv(args.output / "depth_grid.csv")
    runs.to_csv(args.output / "calibration_runs.csv", index=False)
    config_path = args.output / "baseline.json"
    config_path.write_text(json.dumps(asdict(params), indent=2) + "\n", encoding="utf-8")

    holdout = log_returns(prices).loc["2026-01-01":"2026-11-30"]
    if len(holdout) < 3:
        raise ValueError("Not enough SPY returns in the validation period")
    summary, runs = validate(initial_state, params, holdout)
    runs.to_csv(args.output / "validation_runs.csv", index=False)
    pd.DataFrame([summary]).to_csv(args.output / "validation_summary.csv", index=False)
    print(f"Selected depth: {depth}")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
