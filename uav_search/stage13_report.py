"""Freeze before evaluating. Sum over targets, stochastic actions and link outcomes exactly."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_scene import CODES
from uav_search.stage13_task import (
    EMPTY,
    OCCUPIED,
    STATUS,
    WAIT,
    Batch,
    Frozen,
    HarbourGraph,
    links,
    load_actor,
)


def check_actor(root, seed):
    manifest = read(root / 'frozen.json')
    path = root / str(seed) / 'actor.pt'
    locked = read(root / 'training-inputs.json')
    if (
        digest(path) != manifest['weights'][str(seed)]
        or digest(root / 'training-inputs.json') != manifest['inputs']
        or digest(root / 'protocol.json') != locked['config']
        or digest(root / 'geometry.json') != locked['scenario']
        or ('teacher' in locked and digest(root / 'teacher.json') != locked['teacher'])
        or ('parent' in locked and digest(root / 'parent.json') != locked['parent'])
    ):
        raise ValueError('Frozen policy or configuration changed')
    return load_actor(path)


def csv_rows(file, rows):
    temp = file.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(file)


def greedy(old):
    def argmax(x):
        return np.eye(x.shape[-1])[x.argmax(-1)]

    return Frozen(argmax(old.scout), argmax(old.berth))


def test_batch(env):
    rng = np.random.default_rng(env.spec['eval_seed'])
    n = env.spec['holdout_links_per_scene']
    g = np.repeat(np.arange(len(env.keys)), n)
    h = np.broadcast_to(env.spec['histories'], (len(g), len(env.spec['histories'])))
    return Batch(g, h, links(rng, len(g), True))


def evaluate(env, batch, policy):
    i, g, h, y = np.broadcast_arrays(
        np.arange(len(batch))[:, None, None], batch.g[:, None, None], batch.h[:, :, None], np.arange(4)
    )
    s = policy.scout / policy.scout.sum(-1, keepdims=True)
    a = policy.berth / policy.berth.sum(-1, keepdims=True)
    init = env.base[g, h, y]
    out = {}

    def add(name, val):
        out[name] = out.get(name, 0.0) + val

    def value(word):
        return (a[word] * env.hits[g, y]).sum(-1)

    base = value(env.memory[g, h, EMPTY, EMPTY, y])
    for b in range(4):
        pb = s[i, 0, init, b]
        qb = batch.q[i, 0, b] * env.readable[0, g, y, b]
        for rb, q in [(b, qb), (EMPTY, 1 - qb)]:
            branch = pb * q
            if not branch.any():
                continue
            pre = env.memory[g, h, rb, EMPTY, y]
            first = value(pre)
            for c in range(4):
                qc = batch.q[i, 1, c] * env.readable[1, g, y, c]
                for rc, r in [(c, qc), (EMPTY, 1 - qc)]:
                    trans = branch * r
                    if not trans.any():
                        continue
                    weight = trans * s[i, 1, STATUS[pre], c]
                    no_feedback = trans * s[i, 1, init, c]
                    word = env.memory[g, h, rb, rc, y]
                    pair = value(word)
                    late = value(env.memory[g, h, EMPTY, rc, y])
                    gain = pair - env.cost[b] - env.cost[c]
                    add('mass', weight)
                    add('berth', weight * a[word, y])
                    add('success', weight * pair)
                    add('utility', weight * gain)
                    add('legs', weight * ((b != WAIT) + (c != WAIT)))
                    add('ack_utility', (weight - no_feedback) * gain)
                    add('ack_success', (weight - no_feedback) * pair)
                    add('ack_saved_legs', (no_feedback - weight) * (c != WAIT))
                    add('remove_b', weight * (pair - late))
                    add('remove_c', weight * (pair - first))
                    add('remove_both', weight * (pair - base))
                    add('interaction', weight * (pair - late - first + base))
                    add('independent_receipts', weight * (rb != EMPTY and rc != EMPTY and rb != rc))
                    add('blind_attempt', weight * ((b != WAIT) * (OCCUPIED[init, b % 3] == 1)))
    if not np.allclose(out.pop('mass'), 1.0, rtol=0, atol=1e-10):
        raise ValueError('Lost probability mass')
    if not np.allclose(out['utility'], out['success'] - env.cost[0] * out['legs']):
        raise ValueError('Leg cost mismatch')
    if not np.allclose(out['remove_both'], out['remove_b'] + out['remove_c'] - out['interaction']):
        raise ValueError('Coalition identity failed')
    return out


def summarize(env, batch, out):
    count = OCCUPIED[batch.h].sum(-1)

    def row(mask):
        return {k: float(v[mask].mean()) for k, v in out.items()}

    return dict(
        all=row(count >= 0),
        prior={str(j): row(count == j) for j in range(3)},
        scene={k: row(batch.g == i) for i, k in enumerate(env.keys)},
    )


def diagnostic(env, batch, old):
    # Pure information interventions: no change of flight, hidden target, or link forecast.
    s = old.scout.argmax(-1)
    rows = []
    counts = {}

    def record(name, x):
        counts.setdefault(name, []).append(float(x))

    for i, g in enumerate(batch.g):
        for who in range(2):
            # Same physical channel assignment under each archive. Never condition on success.
            n = 'BC'[who]
            b = s[i, who, 0]
            if b != WAIT:
                after = s[i, who, 1 << b]
                record(n + '_moves_if_already_known', after != b)
                record(n + '_selects_other_if_already_known', after != b and after != WAIT)
            for bit in range(3):
                mask = 1 << bit
                a = s[i, who, mask]
                record(n + '_repeated_known', a == bit)
                record(n + '_hold_after_two', s[i, who, 7 ^ mask] == WAIT)
                if who == 1 and a != WAIT:
                    q = batch.q[i, who, :3].copy()
                    q[bit] = -1.0
                    record('C_best_available_given_one_if_scanning', a == q.argmax())
            for x, y in [(0, 1), (0, 2), (1, 2)]:
                left, right = s[i, who, 1 << x], s[i, who, 1 << y]
                record(n + '_strict_cross_switch', left == y and right == x)
                record(n + '_singleton_switch', left != right)
        for h in batch.h[i]:
            b = s[i, 0, h]
            seen = h | (1 << b) if b != WAIT else h
            c = s[i, 1, seen]
            hidden = s[i, 1, h]
            full = int(OCCUPIED[h].sum())
            if full == 0:
                record('pair_if_received', b != WAIT and c != WAIT and b != c)
            if b != WAIT and seen != h:
                record('ack_changes_action_given_new_b', hidden != c)
                if full == 1:
                    record('C_holds_after_useful_receipt', c == WAIT)
                    record(
                        'C_rescues_if_lost_and_holds_if_received',
                        c == WAIT and hidden != WAIT and not OCCUPIED[h, hidden],
                    )
                if full == 0 and hidden == b:
                    record('C_retargets_instead_of_duplicating', c != b and c != WAIT)
            rows.append(
                dict(
                    geometry=env.keys[g],
                    condition=i,
                    archive=h,
                    b=b,
                    c_if_b_received=c,
                    c_if_b_lost=hidden,
                    forecasts=str(batch.q[i, :, :3].tolist()),
                )
            )
    metrics = {k: dict(n=len(v), positive=int(sum(v)), rate=float(np.mean(v))) for k, v in counts.items()}
    return metrics, rows


def view_audit(env):
    measurements = env.scans
    true = np.array(CODES)[None, None]
    prior_caps = {}
    for h in env.spec['histories']:
        caps = []
        for i, joint in enumerate(env.hits):
            words = env.memory[i, h, EMPTY, EMPTY]
            caps.append(sum(joint[words == w].sum(0).max() for w in np.unique(words)) / 4)
        prior_caps[str(h)] = float(np.mean(caps))
    checks = [t for row in env.views for v in row for j in v['checks'] for t in j.values()]
    return dict(
        layouts=env.keys,
        exposures=len(checks),
        reused=sum(v['reused'] for v in checks),
        max_camera_m=max(v['camera_m'] for v in checks),
        max_camera_deg=max(v['angle_deg'] for v in checks),
        used_channel_readings=int(measurements.size),
        missing=int((measurements < 0).sum()),
        errors=int(((measurements >= 0) & (measurements != true)).sum()),
        reachable=int(env.hits.max(-1).sum()),
        conditions=len(env.keys) * 4,
        any_route_ceiling=float(env.hits.max(-1).mean()),
        off_diagonal=int((env.hits * (1 - np.eye(4))).sum()),
        silent_ceiling_by_archive=prior_caps,
    )


def report(root):
    torch.set_num_threads(1)
    if not (root / 'frozen.json').exists():
        raise ValueError('Freeze all actors before testing')
    env = HarbourGraph(root, 'test')
    train = HarbourGraph(root, 'train')
    if train.sources != read(root / 'training-inputs.json')['sources']:
        raise ValueError('Different training graph')
    batch = test_batch(env)
    seal(
        root / 'evaluation-inputs.json',
        dict(test=env.sources, conditions=batch.to_dict(), policies=digest(root / 'frozen.json')),
    )
    report = {'views': {'train': view_audit(train), 'test': view_audit(env)}, 'results': {}}
    details = []
    for seed in env.spec['seeds']:
        old = check_actor(root, seed).freeze(batch)
        sensitivity, decisions = diagnostic(env, batch, old)
        csv_rows(root / str(seed) / 'decisions.csv', decisions)
        record = dict(behavior=sensitivity)
        for label, policy in [('greedy', greedy(old)), ('stochastic', old)]:
            out = evaluate(env, batch, policy)
            record[label] = summarize(env, batch, out)
            for i, g in enumerate(batch.g):
                for j, h in enumerate(batch.h[i]):
                    for y in range(4):
                        details.append(
                            dict(
                                seed=seed,
                                policy=label,
                                condition=i,
                                geometry=env.keys[g],
                                archive=h,
                                target=y,
                                **{k: float(v[i, j, y]) for k, v in out.items()},
                            )
                        )
        report['results'][str(seed)] = record
        print(seed, record['greedy']['all'], flush=True)
    csv_rows(root / 'evaluation.csv', details)
    seal(root / 'results.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    report(p.parse_args().root)
