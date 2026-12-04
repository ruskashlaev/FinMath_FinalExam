"""Download daily Yahoo Finance prices and read the saved CSV offline"""

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


def prepare_prices(table):
    """Check daily quotes and return them in chronological order"""
    if table.empty:
        raise ValueError("No daily prices found")
    columns = ["Date", "Close", "Adj Close"]
    for column in ("Open", "High", "Low", "Volume"):
        if column in table:
            columns.append(column)
    prices = table[columns].copy()

    dates = pd.to_datetime(prices["Date"], format="ISO8601")
    if dates.isna().any():
        raise ValueError("Missing price date")
    prices["Date"] = dates.dt.strftime("%Y-%m-%d")
    if prices["Date"].duplicated().any():
        raise ValueError("Duplicate price date")

    for column in ("Close", "Adj Close"):
        values = pd.to_numeric(prices[column], errors="coerce")
        valid = values.between(0, float("inf"), inclusive="neither")
        if not valid.fillna(False).all():
            raise ValueError(f"Missing or invalid {column}")
        prices[column] = values
    return prices.sort_values("Date")


def read_prices(csv_path: Path):
    """Read daily prices from a saved CSV"""
    prices = prepare_prices(pd.read_csv(csv_path))
    return prices.to_dict("records")


def download_prices(ticker: str, start: date, end: date, csv_path: Path):
    """Save daily prices for an inclusive date range and record their source"""
    import yfinance as yf

    ticker = ticker.strip().upper()
    if len(ticker.split()) != 1 or "," in ticker:
        raise ValueError("Enter exactly one ticker")
    if start > end:
        raise ValueError("The start date must be on or before the end date")

    exclusive_end = end + timedelta(days=1)
    quotes = yf.download(
        ticker,
        start=start.isoformat(),
        end=exclusive_end.isoformat(),
        interval="1d",
        auto_adjust=False,
        multi_level_index=False,
        keepna=True,
        progress=False,
    )
    if quotes is None:
        raise ValueError(f"No data returned for {ticker}")
    prices = prepare_prices(quotes.rename_axis("Date").reset_index())
    metadata = {
        "source": "Yahoo Finance",
        "ticker": ticker,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start": start.isoformat(),
        "requested_end_inclusive": end.isoformat(),
        "first_date": prices["Date"].iloc[0],
        "last_date": prices["Date"].iloc[-1],
        "row_count": len(prices),
        "yfinance_version": yf.__version__,
    }

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(csv_path, index=False)
    metadata_path = csv_path.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return prices.to_dict("records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", type=date.fromisoformat, default="2015-01-01")
    parser.add_argument("--end", type=date.fromisoformat, default="2026-11-30")
    parser.add_argument("--csv", type=Path, default=Path("data/spy_daily.csv"))
    parser.add_argument("--local", action="store_true", help="Read an existing CSV")
    args = parser.parse_args()
    try:
        if args.local:
            prices = read_prices(args.csv)
        else:
            prices = download_prices(args.ticker, args.start, args.end, args.csv)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
    first_date = prices[0]["Date"]
    last_date = prices[-1]["Date"]
    print(f"{len(prices)} daily prices from {first_date} to {last_date}")


if __name__ == "__main__":
    main()
