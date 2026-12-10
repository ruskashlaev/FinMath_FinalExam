"""Run C01 and save the daily results and agent positions.

Prepared with assistance from OpenAI Codex (C01, 2026-12-08).
"""

import argparse
import csv
import json
from dataclasses import asdict, fields
from pathlib import Path

from ..market.environment import MarketState
from .engine import DailyRecord, PositionRecord, RunParameters, run_simulation


def write_csv(path, rows, record_type):
    with path.open('w', newline='', encoding='utf-8') as handle:
        columns = [field.name for field in fields(record_type)]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strategy', required=True, choices=('D', 'DG'))
    parser.add_argument('--scenario', required=True, choices=('control', 'sale', 'news'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--config', type=Path, help='JSON mapping of RunParameters fields')
    initial = parser.add_mutually_exclusive_group(required=True)
    initial.add_argument('--csv', type=Path, help="The team's SPY daily prices CSV")
    initial.add_argument('--demo', action='store_true', help='Use a synthetic initial state for smoke testing')
    parser.add_argument('--output', required=True, type=Path, help='New directory for this run')
    args = parser.parse_args()

    try:
        settings = {}
        if args.config:
            settings = json.loads(args.config.read_text(encoding='utf-8'))
        params = RunParameters(**settings)
        if args.demo:
            state = MarketState(0, 100., 100., (.01, -.01) * 10)
        else:
            from ..market.initial_state import load_initial_state

            state = load_initial_state(args.csv)
        result = run_simulation(args.strategy, args.scenario, params, args.seed, state)
        args.output.mkdir(parents=True, exist_ok=False)
    except (ValueError, TypeError, KeyError, OSError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    write_csv(args.output / 'daily.csv', result.daily, DailyRecord)
    write_csv(args.output / 'positions.csv', result.positions, PositionRecord)
    metadata = {
        'strategy': args.strategy,
        'scenario': args.scenario,
        'seed': args.seed,
        'initial_state_source': 'synthetic demo' if args.demo else str(args.csv),
        'parameters': asdict(params),
        'initial_state': asdict(state),
    }
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2) + "\n", encoding='utf-8')
    print(f'{len(result.daily)} trading days and {len(result.positions)} agent-day records')


if __name__ == '__main__':
    main()
