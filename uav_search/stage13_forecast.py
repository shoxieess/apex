"""Audit action-level forecasts before observing the four hidden-berth outcomes."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.stage12_task import seal
from uav_search.stage13_belief import load_scores, predictions
from uav_search.stage13_demand import values
from uav_search.stage13_report import check_actor, csv_rows, test_batch
from uav_search.stage13_response import projection
from uav_search.stage13_task import Batch, HarbourGraph, put


def stress(env):
    rng = np.random.default_rng(env.spec['paired_seed'])
    n = env.spec['holdout_pairs_per_scene']
    g = np.repeat(np.arange(len(env.keys)), n)
    rates = np.zeros((len(g), 2, 4))
    which = []
    for i in range(len(g)):
        x, y, z = rng.permutation(3)
        rates[i, 0, [x, y, z]] = rng.uniform([0.38, 0.08, 0.08], [0.56, 0.29, 0.29])
        rates[i, 1, [x, y, z]] = rng.uniform([0.22, 0.985, 0.22], [0.45, 0.997, 0.45])
        which.append((int(x), 1 << int(y), 1 << int(z)))
    return Batch(g, np.tile([1, 2, 4], (len(g), 1)), rates.round(4)), which


def evidence(policy, rates, raw, cost):
    # A single available dimension has two equiprobable possible symbols.
    # No sampled target, terminal detector label or status of any unflown leg.
    mass, u = predictions(raw, policy)
    words = [put(0, j, b) for j in range(3) for b in (0, 1)]
    out = []
    for i, q in enumerate(rates):
        projected = projection(words, mass, u, policy.scout[i, 1], q, cost)
        out.append(projected.reshape(3, 2, 3).mean(1))
    return np.array(out)


def summarize(rows):
    def count(items, fn):
        return sum(int(fn(row)) for row in items)

    def result(items):
        return dict(
            n=len(items),
            matches_direction=count(items, lambda r: r['correct_direction']),
            prob_concordant=count(items, lambda r: r['p_change'] > 1e-7),
            greedy_change=count(items, lambda r: r['took_and_avoided']),
            holds_in_low=count(items, lambda r: r['held_in_low']),
            profitable_best=count(items, lambda r: r['best']),
            mean_high=float(np.mean([r['high'] for r in items])) if items else None,
            mean_low=float(np.mean([r['low'] for r in items])) if items else None,
            mean_p_change=float(np.mean([r['p_change'] for r in items])) if items else None,
        )

    signed = [r for r in rows if r['sign_change']]
    predicted = [r for r in rows if r['forecast_reversal']]
    return dict(
        all=result(rows),
        reversals=result(signed),
        optimal_reversals=result([r for r in signed if r['best']]),
        material=result([r for r in rows if r['material']]),
        predicted=len(predicted),
        forecast_verified=count(predicted, lambda r: r['sign_change'] and r['correct_direction']),
        mae=float(np.mean([abs(r['d1'] - r['estimate1']) + abs(r['d2'] - r['estimate2']) for r in rows]) / 2),
    )


def evaluate(env, batch, which, policy, raw, seed):
    forecast = evidence(policy, batch.q, raw, env.spec['leg_cost'])
    q = values(env, batch, policy)
    rows = []
    threshold = env.spec['response_margin']
    for i, g in enumerate(batch.g):
        measured = dict(zip(batch.h[i], q[i], strict=True))
        estimated = dict(zip([1, 2, 4], forecast[i], strict=True))
        cases = [which[i]] if which else [(x, *[1 << j for j in range(3) if j != x]) for x in range(3)]
        for leg, h1, h2 in cases:
            d1, d2 = [measured[h][leg] - measured[h][3] for h in [h1, h2]]
            f1, f2 = [estimated[h][leg] for h in [h1, h2]]
            high, low = (h1, h2) if d1 > d2 else (h2, h1)
            px, py = policy.scout[i, 0, high], policy.scout[i, 0, low]
            rows.append(
                dict(
                    seed=seed,
                    condition=i,
                    geometry=env.keys[g],
                    leg=leg,
                    h1=h1,
                    h2=h2,
                    links=str(batch.q[i].tolist()),
                    estimate1=f1,
                    estimate2=f2,
                    d1=d1,
                    d2=d2,
                    high=max(d1, d2),
                    low=min(d1, d2),
                    high_archive=high,
                    low_archive=low,
                    sign_change=max(d1, d2) > threshold and min(d1, d2) < -threshold,
                    forecast_reversal=max(f1, f2) > threshold and min(f1, f2) < -threshold,
                    correct_direction=(d1 - d2) * (f1 - f2) > 0,
                    material=abs(d1 - d2) >= 0.08,
                    p_change=px[leg] - py[leg],
                    p_high=px[leg],
                    p_low=py[leg],
                    choice_high=px.argmax(),
                    choice_low=py.argmax(),
                    took_and_avoided=px.argmax() == leg and py.argmax() != leg,
                    held_in_low=py.argmax() == 3,
                    best=measured[high].argmax() == leg,
                    expected_order=d1 > d2,
                )
            )
    return rows


def training_audit(root, spec):
    total = accepted = both = both_ok = changed = opened = 0
    for seed in spec['seeds']:
        for j in range(spec['windows']):
            folder = root / str(seed) / f'window{j:02}'
            h = read(folder / 'requests.json')['contexts']['h']
            logs = json.loads(gzip.decompress((folder / 'credit.json.gz').read_bytes()))
            # Only the first instant of a nomination counts for mining precision.
            for row in logs[0]:
                for key in row['chosen']:
                    if key.startswith('response_'):
                        total += 1
                        accepted += int(key in row['verified'])
                        b = int(key.split('_')[1])
                        unknown = h[row['slot']]
                        if all(not (x & (1 << b)) and x in [1, 2, 4] for x in unknown):
                            both += 1
                            both_ok += int(key in row['verified'])
            with np.load(folder / 'rollouts.npz') as store:
                actions = store['b']
            for t, step in enumerate(logs):
                for row in step:
                    for key, terms in row['verified'].items():
                        if not key.startswith('response_'):
                            continue
                        others = [term for k, v in row['verified'].items() if k != key for term in v]
                        for hidx, prefix, leg, _ in terms:
                            if any(v[:3] == [hidx, prefix, leg] for v in others):
                                continue
                            opened += 1
                            # These B draws include the new branch in the conditional estimator.
                            changed += np.isin(actions[t, row['slot'], hidx], [leg, 3]).sum()
    return dict(
        nominated=total,
        verified=accepted,
        same_missing=both,
        same_missing_verified=both_ok,
        exclusive_branches=opened,
        draws_reaching_exclusive_branches=int(changed),
    )


def main(root):
    torch.set_num_threads(1)
    env = HarbourGraph(root, 'test')
    spec = env.spec
    raw = load_scores(root)
    summary = {'training': training_audit(root, spec)}
    for label, (batch, which) in [('natural', (test_batch(env), None)), ('stress', stress(env))]:
        rows = []
        for seed in spec['seeds']:
            policy = check_actor(root, seed).freeze(batch)
            rows.extend(evaluate(env, batch, which, policy, raw, seed))
        csv_rows(root / f'forecast-{label}.csv', rows)
        summary[label] = summarize(rows)
        summary[label]['expected_order_count'] = sum(int(r['expected_order']) for r in rows)
        summary[label]['by_seed'] = {
            str(s): summarize([r for r in rows if r['seed'] == s]) for s in spec['seeds']
        }
        print(label, summary[label]['all'], summary[label]['reversals'], flush=True)
    seal(root / 'forecast.json', summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    main(p.parse_args().root)
