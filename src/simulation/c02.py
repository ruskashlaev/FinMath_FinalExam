"""Run the paired market experiments for C02. Prepared with OpenAI Codex."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from math import isclose
from pathlib import Path
from statistics import mean

from ..market.initial_state import load_initial_state
from .engine import RunParameters, run_simulation

SEEDS = range(3000, 3030)
BURN_IN = 500
SALE_MULTIPLES = (0.5, 0.75, 1.0, 1.5, 2.0)
HEDGE_CAP_MULTIPLE = 2.0


def sale_effect(control, sale, event_step):
    price_before = sale[event_step].spot_before
    differences = []
    for step in range(event_step + 1, event_step + 6):
        differences.append(abs(sale[step].spot - control[step].spot))
    return sum(differences) / price_before


def news_effect(control, news, event_step):
    step = event_step + 2
    return (news[step].spot - control[step].spot) / news[event_step].fundamental_news_usd


def roll_days(control, burn_in):
    return [
        step for step, day in enumerate(control)
        if day.option_roll and step - 7 >= burn_in
    ]


def roll_effect(control, rolls):
    differences = []
    for step in rolls:
        current = control[step]
        earlier = control[step - 7]
        current_gap = abs(current.spot - current.fundamental) / current.fundamental
        earlier_gap = abs(earlier.spot - earlier.fundamental) / earlier.fundamental
        differences.append(current_gap - earlier_gap)
    return mean(differences)


def check_background(first, second):
    for a, b in zip(first, second, strict=True):
        if (a.noise_order, a.fundamental_innovation) != (b.noise_order, b.fundamental_innovation):
            raise ValueError('Paired paths must use the same background shocks')


def run_path(seed, strategy, scenario, params, initial_state, control=None, sale_multiple=None):
    run = run_simulation(strategy, scenario, params, seed, initial_state,
                         record_positions=False, hedge_cap_multiple=HEDGE_CAP_MULTIPLE)
    path = run.daily
    if control is not None:
        check_background(control, path)

    units = [day.dealer_hedge_calls for day in path[BURN_IN:]]
    cap_units = -path[BURN_IN].dealer_client_calls * HEDGE_CAP_MULTIPLE
    if not all(0 <= q <= cap_units + 1e-10 for q in units):
        raise ValueError('Hedge inventory is outside the experiment cap')
    check = {
        'seed': seed, 'strategy': strategy, 'scenario': scenario, 'sale_multiple': sale_multiple,
        'retained_days': len(units), 'max_hedge_units': max(units),
        'cap_days': sum(isclose(q, cap_units, rel_tol=1e-12) for q in units),
    }
    return path, check


def run_seed(seed, params, initial_state):
    controls = {}
    sales = {}
    news = {}
    checks = []
    for strategy in ('D', 'DG'):
        control, check = run_path(seed, strategy, 'control', params, initial_state)
        controls[strategy] = control
        checks.append(check)

        news_path, check = run_path(seed, strategy, 'news', params, initial_state, control)
        news[strategy] = news_effect(control, news_path, params.event_step)
        checks.append(check)

        sales[strategy] = {}
        for multiple in SALE_MULTIPLES:
            sale_params = replace(params, sale_shares=params.sale_shares * multiple)
            sale, check = run_path(seed, strategy, 'sale', sale_params, initial_state,
                                   control, sale_multiple=multiple)
            sales[strategy][multiple] = sale_effect(control, sale, params.event_step)
            checks.append(check)

    control_d, control_dg = controls['D'], controls['DG']
    check_background(control_d, control_dg)
    dates = roll_days(control_d, BURN_IN)
    if dates != roll_days(control_dg, BURN_IN):
        raise ValueError('Roll calendars differ between D and DG')
    if not dates or any(control_d[step - 7].option_roll for step in dates):
        raise ValueError('Need ordinary reference dates for the rolls')

    row = {'seed': seed}
    effects = [
        ('h1', sales['D'][1.0], sales['DG'][1.0]),
        ('h2', news['D'], news['DG']),
        ('h3', roll_effect(control_d, dates), roll_effect(control_dg, dates)),
    ]
    for name, d, dg in effects:
        row[f'{name}_d'] = d
        row[f'{name}_dg'] = dg
        row[f'{name}_diff'] = dg - d

    sensitivity = []
    for multiple in SALE_MULTIPLES:
        d, dg = sales['D'][multiple], sales['DG'][multiple]
        sensitivity.append({'seed': seed, 'sale_multiple': multiple,
                            'h1_d': d, 'h1_dg': dg, 'h1_diff': dg - d})
    return row, sensitivity, checks


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, default=Path('data/spy_daily.csv'))
    parser.add_argument('--baseline', type=Path, default=Path('results/calibration/baseline.json'))
    parser.add_argument('--output', type=Path, default=Path('results/experiments'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Workers must be positive')

    params = RunParameters(**json.loads(args.baseline.read_text(encoding='utf-8')))
    if not 0 < BURN_IN <= params.event_step < params.steps - 5:
        parser.error('The event and five following steps must be after burn-in')
    initial_state = load_initial_state(args.csv)
    run = partial(run_seed, params=params, initial_state=initial_state)

    pairs, sensitivity, checks = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for pair, sale_rows, run_checks in executor.map(run, SEEDS):
            pairs.append(pair)
            sensitivity.extend(sale_rows)
            checks.extend(run_checks)
            print(f'Seed {pair["seed"]}: checked {len(run_checks)} paths', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / 'pairs.csv', pairs)
    write_table(args.output / 'sensitivity_pairs.csv', sensitivity)
    write_table(args.output / 'run_checks.csv', checks)
    manifest = {
        'parameters': asdict(params),
        'burn_in': BURN_IN,
        'seeds': list(SEEDS),
        'sale_multiples': SALE_MULTIPLES,
        'hedge_cap_multiple': HEDGE_CAP_MULTIPLE,
        'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        'data_sha256': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
        'market_paths': len(checks),
    }
    (args.output / 'design.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
