"""Replication on fresh links. Do not treat shared seeds as new geometric scenes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_belief import load_scores
from uav_search.stage13_demand import values
from uav_search.stage13_forecast import evidence
from uav_search.stage13_report import check_actor, csv_rows
from uav_search.stage13_task import WAIT, Batch, HarbourGraph, links


def generate(root, env, plan):
    raw = load_scores(root)
    actors = [check_actor(root, s) for s in env.spec['seeds']]
    rng = np.random.default_rng(plan['sample_seed'])
    n = plan['links_per_layout']
    forecasts = []
    outcomes = []
    for g, key in enumerate(env.keys):
        batch = Batch(np.full(n, g), np.tile([1, 2, 4], (n, 1)), links(rng, n, True))
        forecasts.append(batch.q)
        scores = []
        for actor in actors:
            frozen = actor.freeze(batch)
            q = values(env, batch, frozen)
            projection = evidence(frozen, batch.q, raw, env.spec['leg_cost'])
            scores.append([q, projection, frozen.scout[:, 0, [1, 2, 4]]])
        outcomes.append([np.stack(v) for v in zip(*scores, strict=True)])
        print('processed', key, n, 'forecasts', flush=True)
    data = dict(
        zip(
            ['values', 'predicted', 'p'],
            [np.stack(v, axis=1) for v in zip(*outcomes, strict=True)],
            strict=True,
        )
    )
    data['links'] = np.stack(forecasts)
    return data


def pairing(q, predicted, p, margin, gap):
    # Last two axes are singleton archive dimension and action. Each test leg
    # has precisely two other possible singletons in which it is still missing.
    j = np.arange(3)
    x, y = np.array([[1, 0, 0], [2, 2, 1]])
    d = q - q[..., 3:4]
    a, b = d[..., x, j], d[..., y, j]
    u, v = predicted[..., x, j], predicted[..., y, j]
    high, low = np.where(a > b, x, y), np.where(a > b, y, x)

    def select(matrix, index):
        return np.take_along_axis(matrix, np.broadcast_to(index[..., None], (*index.shape, 4)), axis=-2)

    ph, pl = select(p, high), select(p, low)
    qh, ql = select(q, high), select(q, low)
    ch, cl = ph.argmax(-1), pl.argmax(-1)
    high_value = np.take_along_axis(qh, ch[..., None], axis=-1)[..., 0]
    low_value = np.take_along_axis(ql, cl[..., None], axis=-1)[..., 0]
    rh = qh.max(-1) - high_value
    rl = ql.max(-1) - low_value
    return dict(
        d1=a,
        d2=b,
        estimate1=u,
        estimate2=v,
        high_archive=1 << high,
        low_archive=1 << low,
        choice_high=ch,
        choice_low=cl,
        reverse=(np.maximum(a, b) > margin) & (np.minimum(a, b) < -margin),
        predicted_reverse=(np.maximum(u, v) > margin) & (np.minimum(u, v) < -margin),
        direction=(a - b) * (u - v) > 0,
        material=np.abs(a - b) >= gap,
        best=qh.argmax(-1) == j,
        strict=(ch == j) & (cl != j),
        held=(ch == j) & (cl == WAIT),
        better_taken=high_value > np.maximum(a, b) + qh[..., WAIT] + 1e-8,
        avoid=cl != j,
        both_optimal=(rh <= 1e-8) & (rl <= 1e-8),
        regret_high=rh,
        regret_low=rl,
        p_delta=np.diagonal(ph - pl, axis1=-2, axis2=-1),
    )


def summarize(records):
    r = records

    def count(mask):
        if not mask.any():
            return dict(n=0)
        n = int(mask.sum())
        return dict(
            n=n,
            distinct_layout_link_leg=int(mask.any(0).sum()),
            distinct_layout_link=int(mask.any((0, -1)).sum()),
            **{
                k: int(r[k][mask].sum())
                for k in ['direction', 'strict', 'held', 'best', 'better_taken', 'avoid', 'both_optimal']
            },
            concordant=int((r['p_delta'][mask] > 1e-7).sum()),
            max_regret=float(np.maximum(r['regret_high'], r['regret_low'])[mask].max()),
            mean_regret=float(((r['regret_high'] + r['regret_low']) * 0.5)[mask].mean()),
        )

    return dict(
        all=count(np.ones_like(r['reverse'])),
        reversal=count(r['reverse']),
        best_reversal=count(r['reverse'] & r['best']),
        alternative=count(r['reverse'] & ~r['best']),
        large_gap=count(r['material']),
        predicted=int(r['predicted_reverse'].sum()),
        forecast_verified=int((r['predicted_reverse'] & r['reverse'] & r['direction']).sum()),
        mae=float((np.abs(r['d1'] - r['estimate1']) + np.abs(r['d2'] - r['estimate2'])).mean() / 2),
    )


def run(root, offline=False):
    torch.set_num_threads(1)
    env = HarbourGraph(root, 'test')
    plan = read(config.ROOT / 'configs/grpo_stage13_confirmation.json')
    if not (root / 'response.json').exists() or env.spec['response_margin'] != plan['reversal_margin']:
        raise ValueError('Wrong continuation or threshold')
    earlier = read(root / 'evaluation-inputs.json')
    if env.sources != earlier['test'] or digest(root / 'frozen.json') != earlier['policies']:
        raise ValueError('Unexpected physical inputs or weights')
    seal(root / 'confirmation-plan.json', dict(plan=plan, frozen=earlier['policies'], test=env.sources))
    path = root / 'confirmation.npz'
    if offline:
        if digest(path) != read(root / 'confirmation.json')['archive']:
            raise ValueError('Expected the original confirmation archive')
        with np.load(path) as z:
            data = dict(z)
    else:
        data = generate(root, env, plan)
        if path.exists():
            with np.load(path) as z:
                for k, v in data.items():
                    np.testing.assert_array_equal(v, z[k])
        else:
            tmp = path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp, **data)
            tmp.replace(path)
    all_q = np.concatenate(
        [data['links'].reshape(-1, 8), np.array(earlier['conditions']['q']).reshape(-1, 8)]
    )
    if len(np.unique(all_q, axis=0)) != len(all_q):
        raise ValueError('Duplicated channel forecast')
    r = pairing(
        data['values'], data['predicted'], data['p'], plan['reversal_margin'], plan['material_difference']
    )
    stats = summarize(r)
    print(stats, flush=True)
    for name, labels, axis in [('seed', env.spec['seeds'], 0), ('layout', env.keys, 1)]:
        stats[name] = {
            str(label): summarize({k: np.take(v, [i], axis=axis) for k, v in r.items()})
            for i, label in enumerate(labels)
        }
    stats['archive'] = digest(path)
    stats['axes'] = ['seed', 'layout', 'forecast', 'singleton_index', 'action']
    seal(root / 'confirmation.json', stats)
    export = []
    # Save all reversal cases and the largest regret in each (seed, layout) block.
    max_regret = np.maximum(r['regret_high'], r['regret_low'])
    peak = max_regret.max((2, 3), keepdims=True)
    for s, g, i, j in np.argwhere(r['reverse'] | ((max_regret == peak) & (peak > 0))):
        ix = s, g, i, j
        export.append(
            dict(
                seed=env.spec['seeds'][s],
                layout=env.keys[g],
                forecast=i,
                leg=j,
                links=data['links'][g, i].tolist(),
                **{k: v[ix] for k, v in r.items()},
            )
        )
    if export:
        csv_rows(root / 'confirmation-cases.csv', export)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    run(args.root, args.offline)
