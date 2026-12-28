"""Audit blind path nomination after training, including all unselected paths.

The balanced audit is separate from policy evaluation. For each recorded geometry
and ordered pair of scout actions it probes the same delivery under reciprocal
archive edits. Terminal fitness is not in the decision-model request.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.stage12_task import seal
from uav_search.stage13_belief import load_scores, propose
from uav_search.stage13_credit import Intervention
from uav_search.stage13_jev import PATHS, PROMPTS, eligible, mine, pilots
from uav_search.stage13_report import check_actor, csv_rows, test_batch
from uav_search.stage13_task import Batch, Frozen, HarbourGraph


def score_set(folder, env, batch, old, items, noms, tag):
    scores = read(folder / 'scores.json')['scores']
    rows = []
    for i, (item, names, score) in enumerate(zip(items, noms, scores, strict=True)):
        probe = Intervention(env, batch, old, i, item)
        observed, alternative = probe.game(0), probe.game(1)
        paths, demand = eligible(item)
        de = observed['early'] - alternative['early']
        dl = observed['late'] - alternative['late']
        for name in PROMPTS:
            terms = probe.decide(name)
            rows.append(
                dict(
                    set=tag,
                    slot=i,
                    geometry=env.keys[batch.g[i]],
                    target=item['y'],
                    h=batch.h[i, 0],
                    alt=batch.h[i, 1],
                    b=item['b'],
                    c=item['c'],
                    rb=item['rb'],
                    rc=item['rc'],
                    family='path' if name in PATHS else 'demand',
                    hypothesis=name,
                    eligible=name in paths + demand,
                    chosen=name in names,
                    valid=bool(terms),
                    score=score[name],
                    early=observed['early'],
                    late=observed['late'],
                    delta_b=de,
                    delta_c=dl,
                    interaction=observed['joint'],
                    ack_gain=probe.ack()['gain'],
                    before=observed['values'][0],
                    b_only=observed['values'][1],
                    c_only=observed['values'][2],
                    both=observed['values'][3],
                    alt_before=alternative['values'][0],
                    alt_b_only=alternative['values'][1],
                    alt_c_only=alternative['values'][2],
                    alt_both=alternative['values'][3],
                )
            )
    return rows


def fraction(a, b):
    return a / b if b else None


def counts(rows):
    votes = sum(1 for r in rows if r['chosen'])
    tp = sum(1 for r in rows if r['valid'] and r['chosen'])
    valid = sum(1 for r in rows if r['valid'])
    n = sum(1 for r in rows if r['eligible'])
    return dict(
        eligible=n,
        valid=valid,
        nominated=votes,
        verified=tp,
        precision=fraction(tp, votes),
        recall=fraction(tp, valid),
        prevalence=fraction(valid, n),
    )


def summarize(rows):
    pilots = [rows[i : i + len(PROMPTS)] for i in range(0, len(rows), len(PROMPTS))]
    report = dict(
        pilots=len(pilots),
        by_hypothesis={name: counts([r for r in rows if r['hypothesis'] == name]) for name in PROMPTS},
    )
    for family in ['path', 'demand']:
        block = [r for r in rows if r['family'] == family]
        summary = counts(block)
        available = 0
        possible = 0
        blind = []
        for p in pilots:
            candidates = [r for r in p if r['family'] == family and r['eligible']]
            if not candidates:
                continue
            possible += 1
            valid = sum(r['valid'] for r in candidates)
            available += int(valid > 0)
            blind.append(valid / len(candidates))
        # The eligible base rate is a property of the finite label set. No other selector is trained.
        summary.update(
            nonempty=possible,
            any_valid=available,
            coverage_when_possible=fraction(summary['verified'], available),
            mean_candidate_prevalence=float(np.mean(blind)) if blind else None,
        )
        report[family] = summary
    votes = []
    direct = []
    for p in pilots:
        table = {v['hypothesis']: v for v in p}
        for agent, name in [('b', 'early'), ('c', 'late')]:
            pos, neg = table['higher_' + agent], table['lower_' + agent]
            if pos['valid'] or neg['valid']:
                votes.append((pos['score'] - neg['score']) * pos['delta_' + agent])
            if table[name]['eligible']:
                direct.append((table[name]['valid'], table[name]['score']))
    positive = np.array([v for valid, v in direct if valid])
    negative = np.array([v for valid, v in direct if not valid])
    if positive.size and negative.size:
        gap = positive[:, None] - negative
        report['direct_auc'] = float((gap > 0).mean() + 0.5 * (gap == 0).mean())
    report['direction'] = dict(
        nontrivial=len(votes),
        correct=sum(1 for x in votes if x > 0),
        ties=votes.count(0),
        accuracy=fraction(sum(1 for x in votes if x > 0), len(votes)),
    )
    return report


def archived(root, env):
    rows = []
    for seed in env.spec['seeds']:
        check_actor(root, seed)
        for w in range(env.spec['windows']):
            label = f'{seed}/window{w:02}'
            folder = root / label
            record = read(folder / 'requests.json')
            batch = Batch(**{k: np.array(v) for k, v in record['contexts'].items()})
            items = record['pilots']
            with np.load(folder / 'rollouts.npz') as data:
                old = Frozen(data['scout'][0], data['berth'][0])
            if env.spec.get('estimator') == 'conditional':
                names = propose(folder, batch, items, old, load_scores(root), env.spec, offline=True)
            else:
                names = mine(folder, batch, items, offline=True)
            rows.extend(score_set(folder, env, batch, old, items, names, label))
    csv_rows(root / 'pilot-labels.csv', rows)
    return summarize(rows)


def paired(root, env, offline):
    base = test_batch(env)
    rng = np.random.default_rng(env.spec['mining_seed'])
    gs, hs, qs, fixed = [], [], [], []
    for g in range(len(env.keys)):
        indices = np.where(base.g == g)[0]
        for j, (b, c, m) in enumerate(product(range(3), range(3), (1, 2, 4))):
            for history in [[0, m], [m, 0]]:
                gs.append(g)
                hs.append(history)
                qs.append(base.q[indices[j % len(indices)]])
                fixed.append(((j + g) % 4, b, c))
    batch = Batch(np.array(gs), np.array(hs), np.array(qs))
    seed = env.spec['seeds'][0]
    old = check_actor(root, seed).freeze(batch)
    items = pilots(env, batch, old, rng, fixed=fixed)
    folder = root / 'blind-audit'
    if env.spec.get('estimator') == 'conditional':
        names = propose(folder, batch, items, old, load_scores(root), env.spec, offline=offline)
    else:
        names = mine(folder, batch, items, offline=offline)
    rows = score_set(folder, env, batch, old, items, names, 'holdout')
    csv_rows(folder / 'labels.csv', rows)
    report = summarize(rows)
    reciprocal = []
    for i in range(0, len(items), 2):
        for letter in 'bc':
            votes = []
            for j in (i, i + 1):
                data = rows[j * len(PROMPTS) : (j + 1) * len(PROMPTS)]
                hypotheses = {d['hypothesis']: d for d in data}
                hi, lo = hypotheses['higher_' + letter], hypotheses['lower_' + letter]
                if hi['valid'] or lo['valid']:
                    votes.append((hi['score'] - lo['score']) * hi['delta_' + letter] > 0)
            if votes:
                if len(votes) != 2:
                    raise ValueError('Broken reciprocal symmetry')
                reciprocal.append(all(votes))
    report.update(
        both_directions=dict(
            pairs=len(reciprocal),
            correct=int(sum(reciprocal)),
            rate=float(np.mean(reciprocal)) if reciprocal else None,
        )
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    result = dict(
        training_pilots=archived(args.root, HarbourGraph(args.root, 'train')),
        balanced=paired(args.root, HarbourGraph(args.root, 'test'), args.offline),
    )
    seal(args.root / 'mining.json', result)
    for k, v in result.items():
        print(k, v['path'], v['demand'], v['direction'])


if __name__ == '__main__':
    main()
