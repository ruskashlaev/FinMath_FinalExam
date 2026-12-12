"""Test paired outcomes and plot the sensitivity to sale size.

Prepared with assistance from OpenAI Codex (C03).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = .05
SALE_MULTIPLES = (.5, .75, 1., 1.5, 2.)


def read_pairs(path, hypotheses, *, sensitivity=False):
    keys = ['sale_multiple', 'seed'] if sensitivity else ['seed']
    columns = keys + [f'{h}_{suffix}' for h in hypotheses for suffix in ('d', 'dg', 'diff')]
    pairs = pd.read_csv(path).loc[:, columns].apply(pd.to_numeric, errors='raise')
    if pairs.empty or not np.isfinite(pairs.to_numpy()).all():
        raise ValueError(f'{path.name} needs finite paired outcomes.')
    if (pairs['seed'] % 1 != 0).any() or pairs.duplicated(keys).any():
        raise ValueError(f'{path.name} needs one integer seed per pair.')
    for h in hypotheses:
        difference = pairs[f'{h}_dg'] - pairs[f'{h}_d']
        if not np.allclose(difference, pairs[f'{h}_diff'], rtol=1e-10, atol=1e-12):
            raise ValueError(f'{path.name}: {h} differences must be DG minus D.')
    return pairs.sort_values(keys, ignore_index=True)


def mean_test(differences, alternative):
    effect = differences.mean()
    sd = differences.std(ddof=1) if len(differences) > 1 else np.nan
    if sd == 0 or not np.isfinite(sd):
        return effect, np.nan, np.nan, np.nan, np.nan

    df = len(differences) - 1
    se = sd / np.sqrt(len(differences))
    t = effect / se
    p = stats.t.cdf(t, df) if alternative == 'less' else stats.t.sf(t, df)
    margin = stats.t.ppf(1 - ALPHA / 2, df) * se
    return effect, t, p, effect - margin, effect + margin


def sign_test(differences):
    n_used = int(np.count_nonzero(differences))
    n_negative = int((differences < 0).sum())
    if not n_used:
        return n_used, n_negative, np.nan, np.nan, np.nan, np.nan

    result = stats.binomtest(n_negative, n_used, p=.5, alternative='greater')
    interval = stats.binomtest(n_negative, n_used).proportion_ci(confidence_level=1 - ALPHA)
    return n_used, n_negative, result.statistic, result.pvalue, interval.low, interval.high


def holm(p_values):
    adjusted = np.full(len(p_values), np.nan)
    order = [i for i, p in enumerate(p_values) if np.isfinite(p)]
    order.sort(key=lambda i: p_values[i])

    # Use the planned number of tests even if one test is undefined.
    previous = 0.0
    for rank, i in enumerate(order):
        p = (len(p_values) - rank) * p_values[i]
        previous = max(previous, p)
        adjusted[i] = min(previous, 1.0)
    return adjusted


def test_hypotheses(pairs):
    rows = []
    for h, alternative, units in (
        ('h1', 'less', 'fraction of pre-sale price'),
        ('h2', 'greater', 'fraction of nonzero pairs with DG below D'),
        ('h3', 'greater', 'fraction of fundamental value'),
    ):
        differences = pairs[f'{h}_diff'].to_numpy()
        n_pairs = len(differences)
        n_zero = int((differences == 0).sum())
        if h == 'h2':
            n_used, statistic, effect, p, low, high = sign_test(differences)
            test = 'exact sign'
            statistic_name = 'negative pair count'
            prediction = 'negative fraction > 0.5'
        else:
            n_used = n_pairs
            effect, statistic, p, low, high = mean_test(differences, alternative)
            test = 'paired t'
            statistic_name = 't'
            prediction = f'mean DG minus D {"<" if h == "h1" else ">"} 0'

        rows.append({
            'hypothesis': h.upper(), 'test': test, 'alternative': prediction,
            'n_pairs': n_pairs, 'n_used': n_used, 'n_zero': n_zero,
            'statistic_name': statistic_name, 'statistic': statistic,
            'p_value': p, 'effect': effect, 'ci_low': low, 'ci_high': high, 'units': units,
            'median_difference_dg_minus_d': np.median(differences),
        })

    for row, adjusted in zip(rows, holm([row['p_value'] for row in rows])):
        row['p_holm'] = adjusted
        decision = 'insufficient evidence'
        if np.isnan(adjusted):
            decision = 'not testable'
        elif adjusted <= ALPHA:
            decision = 'supports predicted direction'
        row['decision'] = decision
    return pd.DataFrame(rows)


def check_assumptions(pairs):
    rows = []
    rng = np.random.default_rng(19882)
    for h in ('h1', 'h2', 'h3'):
        differences = pairs[f'{h}_diff'].to_numpy()
        sd = differences.std(ddof=1) if len(differences) > 1 else np.nan
        row = {
            'hypothesis': h.upper(), 'n_pairs': len(differences),
            'finite_outcomes': bool(np.isfinite(differences).all()),
            'unique_seeds': pairs['seed'].is_unique, 'difference_sd': sd,
            'max_abs_standardized_difference': np.nan,
            'shapiro_w': np.nan, 'shapiro_p': np.nan,
            'bootstrap_mean_ci_low': np.nan, 'bootstrap_mean_ci_high': np.nan,
        }
        if h == 'h2':
            note = 'The sign test uses nonzero pairs and has no normality assumption.'
        elif len(differences) < 3 or sd == 0 or not np.isfinite(sd):
            note = 'Shapiro-Wilk is unavailable for these differences.'
        else:
            w, p = stats.shapiro(differences)
            means = rng.choice(differences, size=(10_000, len(differences))).mean(axis=1)
            low, high = np.quantile(means, [.025, .975])
            row.update({
                'max_abs_standardized_difference': np.abs((differences - differences.mean()) / sd).max(),
                'shapiro_w': w, 'shapiro_p': p,
                'bootstrap_mean_ci_low': low, 'bootstrap_mean_ci_high': high,
            })
            if p < ALPHA:
                note = 'Shapiro-Wilk detects a departure from normality. Compare the bootstrap interval.'
            else:
                note = 'Shapiro-Wilk finds no clear departure from normality.'
        row['note'] = note
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_sensitivity(pairs, sensitivity):
    if tuple(sensitivity['sale_multiple'].unique()) != SALE_MULTIPLES:
        raise ValueError('Use sale multiples 0.5, 0.75, 1, 1.5 and 2.')

    rows = []
    for multiple, group in sensitivity.groupby('sale_multiple', sort=True):
        if group['seed'].tolist() != pairs['seed'].tolist():
            raise ValueError(f'Sale multiple {multiple:g} must use the same seeds as baseline.')
        columns = ['h1_d', 'h1_dg', 'h1_diff']
        if multiple == 1 and not np.allclose(group[columns], pairs[columns], rtol=1e-10, atol=1e-12):
            raise ValueError('Sale multiple 1 must reproduce the baseline H1 pairs.')

        values = group['h1_diff'].to_numpy()
        effect, _, _, low, high = mean_test(values, 'less')
        rows.append({
            'sale_multiple': multiple, 'n_pairs': len(values),
            'mean_d': group['h1_d'].mean(), 'mean_dg': group['h1_dg'].mean(),
            'mean_difference_dg_minus_d': effect, 'ci_low': low, 'ci_high': high,
            'units': 'fraction of pre-sale price',
        })
    return pd.DataFrame(rows)


def plot_sensitivity(table, path):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(figsize=(7, 4), layout='constrained')
    ax = figure.subplots()
    ax.axhline(0, color='.55', linewidth=.8, linestyle='--')
    x = table['sale_multiple']
    effect = table['mean_difference_dg_minus_d']
    ax.plot(x, effect, marker='o', color='#176479', linewidth=1.5)
    valid = table['ci_low'].notna() & table['ci_high'].notna()
    if valid.any():
        ax.errorbar(x[valid], effect[valid],
                    yerr=[effect[valid] - table.loc[valid, 'ci_low'],
                          table.loc[valid, 'ci_high'] - effect[valid]],
                    fmt='none', capsize=4, color='#176479')
    ax.set(title='H1. Paired effect by sale size', xlabel='Sale size / baseline sale',
           ylabel='DG minus D (% of pre-sale price)', xticks=SALE_MULTIPLES)
    ax.set_xticklabels(['0.5×', '0.75×', '1×', '1.5×', '2×'])
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', color='.91')
    ax.spines[['right', 'top']].set_visible(False)
    figure.savefig(path, dpi=180)


def analyze(input_dir, output_dir):
    pairs = read_pairs(input_dir / 'pairs.csv', ('h1', 'h2', 'h3'))
    sensitivity = read_pairs(input_dir / 'sensitivity_pairs.csv', ('h1',), sensitivity=True)
    tests = test_hypotheses(pairs)
    assumptions = check_assumptions(pairs)
    sale_sizes = summarize_sensitivity(pairs, sensitivity)

    output_dir.mkdir(parents=True, exist_ok=True)
    tests.to_csv(output_dir / 'hypothesis_tests.csv', index=False)
    assumptions.to_csv(output_dir / 'assumption_checks.csv', index=False)
    sale_sizes.to_csv(output_dir / 'sensitivity.csv', index=False)
    plot_sensitivity(sale_sizes, output_dir / 'sensitivity.png')
    return tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/experiments'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    tests = analyze(args.input, args.output or args.input)
    print(tests[['hypothesis', 'n_used', 'effect', 'p_holm', 'decision']].to_string(index=False))


if __name__ == '__main__':
    main()
