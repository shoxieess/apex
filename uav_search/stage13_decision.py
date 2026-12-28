"""Post-freeze choice audit. Keep all four B options when diagnosing a sign reversal."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.stage12_task import seal
from uav_search.stage13_belief import load_scores
from uav_search.stage13_demand import values
from uav_search.stage13_forecast import evaluate, stress, summarize
from uav_search.stage13_report import check_actor, csv_rows, test_batch
from uav_search.stage13_scene import CODES
from uav_search.stage13_task import WAIT, WORDS, Batch, HarbourGraph


def analyze_choice(row, options):
    hi, lo = row['high_archive'], row['low_archive']
    a, b, j = row['choice_high'], row['choice_low'], row['leg']
    upper, lower = options[hi], options[lo]
    if not np.allclose(
        [upper[j] - upper[WAIT], lower[j] - lower[WAIT]], [row['high'], row['low']], atol=1e-10, rtol=0
    ):
        raise ValueError('Wrong action or history')
    return {
        **row,
        'values_high': upper.tolist(),
        'values_low': lower.tolist(),
        'regret_high': float(upper.max() - upper[a]),
        'regret_low': float(lower.max() - lower[b]),
        'better_taken': bool(upper[a] > upper[j] + 1e-8),
        'avoided_when_costly': bool(b != j),
        'changed_action': bool(a != b),
        'both_optimal': bool(upper[a] >= upper.max() - 1e-8 and lower[b] >= lower.max() - 1e-8),
    }


def counts(rows):
    n = len(rows)
    if not n:
        return {'n': 0}
    return dict(
        n=n,
        unique_scenarios=len({(x['condition'], x['leg']) for x in rows}),
        both_optimal=sum(r['both_optimal'] for r in rows),
        better_taken=sum(r['better_taken'] for r in rows),
        avoided_when_costly=sum(r['avoided_when_costly'] for r in rows),
        changed_action=sum(r['changed_action'] for r in rows),
        strict_switch=sum(int(r['took_and_avoided']) for r in rows),
        flew_then_held=sum(int(r['took_and_avoided'] and r['held_in_low']) for r in rows),
        mean_regret_high=float(np.mean([r['regret_high'] for r in rows])),
        mean_regret_low=float(np.mean([r['regret_low'] for r in rows])),
        max_regret=float(max(max(r['regret_high'], r['regret_low']) for r in rows)),
    )


def classify(rows):
    flips = [r for r in rows if r['sign_change']]
    return dict(
        all=counts(rows),
        reversal=counts(flips),
        best=counts([r for r in flips if r['best']]),
        alternative=counts([r for r in flips if not r['best']]),
        large_gap=counts([r for r in rows if r['material']]),
    )


def summarize_layouts(root):
    # Layout, not the many shared counterfactual suffixes, is the resampling unit.
    d = read(root / 'results.json')
    rng = np.random.default_rng(1993181)
    n = len(d['views']['test']['layouts'])
    indices = rng.integers(n, size=(10000, n))
    table = {}
    for mode in ['greedy', 'stochastic']:
        runs = [r[mode] for r in d['results'].values()]
        estimates = {}
        for name in runs[0]['all']:
            per_layout = np.array(
                [[r['scene'][k][name] for k in d['views']['test']['layouts']] for r in runs]
            ).mean(0)
            samples = per_layout[indices].mean(1)
            m = np.mean([r['all'][name] for r in runs])
            if not np.isclose(m, per_layout.mean()):
                raise ValueError('Inconsistent layout weights')
            estimates[name] = dict(
                mean=float(m),
                range_by_layout=[float(per_layout.min()), float(per_layout.max())],
                layout_percentile=np.quantile(samples, [0.025, 0.975]).tolist(),
            )
        table[mode] = dict(
            all=estimates,
            prior={
                p: {name: float(np.mean([r['prior'][p][name] for r in runs])) for name in estimates}
                for p in ['0', '1', '2']
            },
        )
    behavior = [r['behavior'] for r in d['results'].values()]
    table['behavior'] = {
        name: {key: sum(b.get(name, {}).get(key, 0) for b in behavior) for key in ['positive', 'n']}
        for name in sorted(set().union(*behavior))
    }
    return table


def compatibility(raw):
    legal = ((WORDS[:, None] == 0) | (WORDS[:, None] - 1 == np.asarray(CODES))).all(-1)
    actual = raw >= 0.5
    valid = legal.any(-1)
    return dict(
        all_correct=int((legal == actual).sum()),
        n=int(legal.size),
        consistent_correct=int((legal[valid] == actual[valid]).sum()),
        consistent_n=int(legal[valid].size),
        all_four_correct=int((legal == actual).all(-1).sum()),
        mailboxes=int(len(raw)),
        negative_max=float(raw[~legal].max()),
        positive_min=float(raw[legal].min()),
    )


def run(root):
    torch.set_num_threads(1)
    report = dict(stratified=summarize_layouts(root), teacher=compatibility(load_scores(root)))
    if (root / 'response.json').exists():
        prior = read(root / 'forecast.json')
        env = HarbourGraph(root, 'test')
        live = env.spec['live']
        h1, h2 = live['histories']
        common = next(j for j in range(3) if not (h1 | h2) & (1 << j))
        link = Batch(
            np.array([env.keys.index(live['geometry'])]),
            np.array([[1, 2, 4]]),
            np.pad(np.array([live['links']]), ((0, 0), (0, 0), (0, 1))),
        )
        for name, (batch, which) in [
            ('natural', (test_batch(env), None)),
            ('stress', stress(env)),
            ('live', (link, [(common, h1, h2)])),
        ]:
            rows = []
            for seed in env.spec['seeds']:
                if name == 'live' and seed != live['seed']:
                    continue
                policy = check_actor(root, seed).freeze(batch)
                tests = evaluate(env, batch, which, policy, load_scores(root), seed)
                q = values(env, batch, policy)
                for trial in tests:
                    i = trial['condition']
                    options = dict(zip(batch.h[i], q[i], strict=True))
                    rows.append(analyze_choice(trial, options))
            if name != 'live' and any(prior[name][k] != v for k, v in summarize(rows).items()):
                raise ValueError('Different forecasts')
            csv_rows(root / f'decisions-{name}.csv', rows)
            report[name] = classify(rows)
            print(name, report[name]['reversal'], report[name]['alternative'])
    seal(root / 'decision-audit.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    run(p.parse_args().root)
