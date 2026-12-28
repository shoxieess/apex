"""Matched B-action effects when the same clue is absent in both receiver histories."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.grpo_stage6 import read
from uav_search.stage12_task import seal
from uav_search.stage13_conditional import suffix
from uav_search.stage13_report import check_actor, csv_rows, test_batch
from uav_search.stage13_task import HarbourGraph


def values(env, batch, policy):
    # Offline measurement on the frozen policies. The action set is exhausted
    # here, never sent to the pilot selector.
    mask = np.zeros((*batch.h.shape, 5, 4), bool)
    mask[:, :, 0, :] = True
    payout = np.arange(2)[:, None] - env.spec['leg_cost'] * np.arange(3)
    total = np.zeros((*batch.h.shape, 4))
    for y in range(4):
        labels = np.full((*batch.h.shape, 1), y)
        laws = suffix(env, batch, policy, labels, mask)[:, :, 0]
        total += (laws * payout).sum((-1, -2)) / 4
    return total


def analyze(root):
    params = read(config.ROOT / 'configs/grpo_stage13_demand.json')
    seal(root / 'demand-design.json', params)
    e = HarbourGraph(root, 'test')
    if not np.array_equal(e.base, np.broadcast_to(np.arange(8)[None, :, None], e.base.shape)):
        raise ValueError('Matched archive unavailable')
    batch = test_batch(e)
    rows = []
    known = []
    for seed in e.spec['seeds']:
        policy = check_actor(root, seed).freeze(batch)
        q = values(e, batch, policy)
        for i, g in enumerate(batch.g):
            p = policy.scout[i, 0]
            u = dict(zip(batch.h[i], q[i], strict=True))
            action = p[0].argmax()
            if action != 3:
                a = 1 << action
                known.append(
                    dict(
                        seed=seed,
                        geometry=e.keys[g],
                        forecast=i,
                        leg=action,
                        without=float(u[0][action] - u[0][3]),
                        known=float(u[a][action] - u[a][3]),
                        choice=p[a].argmax(),
                        prob_before=p[0, action],
                        prob_after=p[a, action],
                    )
                )
            for b in range(3):
                x, y = [1 << j for j in range(3) if j != b]
                dx = u[x][b] - u[x][3]
                dy = u[y][b] - u[y][3]
                win, lose = (x, y) if dx > dy else (y, x)
                margin = params['reversal_margin']
                benefit = max(dx, dy)
                loss = min(dx, dy)
                plays = p[win].argmax() == b and p[lose].argmax() != b
                rows.append(
                    dict(
                        seed=seed,
                        geometry=e.keys[g],
                        forecast=i,
                        leg=b,
                        archive1=x,
                        archive2=y,
                        effect1=dx,
                        effect2=dy,
                        prob1=p[x, b],
                        prob2=p[y, b],
                        chosen1=p[x].argmax(),
                        chosen2=p[y].argmax(),
                        gap=abs(dx - dy),
                        change=p[win, b] - p[lose, b],
                        both_correct=plays,
                        best=u[win].argmax() == b,
                        reversal=benefit > margin and loss < -margin,
                        net_positive=benefit > 0,
                        net_negative=loss < 0,
                    )
                )
    csv_rows(root / 'same-missing.csv', rows)
    csv_rows(root / 'same-known.csv', known)

    def stats(data):
        material = [item for item in data if item['gap'] >= params['material_gap']]
        flip = [item for item in data if item['reversal']]
        best = [item for item in flip if item['best']]

        def stats_for(items):
            return dict(
                n=len(items),
                concordant=sum(int(item['change'] > 1e-7) for item in items),
                ties=sum(int(abs(item['change']) <= 1e-7) for item in items),
                greedy_switch=sum(int(item['both_correct']) for item in items),
                mean_probability_change=float(np.mean([d['change'] for d in items])) if items else None,
            )

        return dict(
            total=len(data),
            material=stats_for(material),
            reversal=stats_for(flip),
            best_reversal=stats_for(best),
        )

    full = stats(rows)
    result = dict(
        unknown_both=full,
        by_seed={str(s): stats([d for d in rows if d['seed'] == s]) for s in e.spec['seeds']},
        known=dict(
            n=len(known),
            mean_without=float(np.mean([d['without'] for d in known])),
            mean_with=float(np.mean([d['known'] for d in known])),
            positive_without=sum(int(d['without'] > 0) for d in known),
            negative_with=sum(int(d['known'] < 0) for d in known),
            avoid=sum(int(d['choice'] != d['leg']) for d in known),
        ),
    )
    seal(root / 'demand.json', result)
    print(result['known'], full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(1)
    analyze(parser.parse_args().root)
