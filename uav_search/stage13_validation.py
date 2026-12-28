"""Independent post-freeze checks of GRPO branches and the chain of custody.

Reconstruct each branch law with scalar nested loops, then compare to every
archived vectorized distribution and check a perturbed clipped policy.
"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_conditional import coefficients
from uav_search.stage13_report import check_actor
from uav_search.stage13_task import EMPTY, WAIT, Batch, Frozen, HarbourGraph


def brute(env, g, h, y, q, pc, pa, prefix, choice):
    out = np.zeros((2, 3))
    if prefix:
        upstream = [(prefix - 1, 1.0)]
        n = 0
    else:
        rate = q[0, choice] * env.readable[0, g, y, choice]
        upstream = [(choice, rate), (EMPTY, 1.0 - rate)]
        n = int(choice != WAIT)
    for r1, left in upstream:
        if not left:
            continue
        options = [(choice, 1.0)] if prefix else enumerate(pc[env.status[g, h, r1, EMPTY, y]])
        for c, p in options:
            nlegs = n + int(c != WAIT)
            rate = q[1, c] * env.readable[1, g, y, c]
            for r2, right in [(c, rate), (EMPTY, 1.0 - rate)]:
                if not right:
                    continue
                for a, pr in enumerate(pa[env.memory[g, h, r1, r2, y]]):
                    out[int(env.hits[g, y, a]), nlegs] += left * p * right * pr
    return out


def check_atoms(env, batch, policy, labels, sets, atoms):
    prob = policy.berth / policy.berth.sum(-1, keepdims=True)
    pc = policy.scout[:, 1]
    pc = pc / pc.sum(-1, keepdims=True)
    errors = []
    if atoms[~sets].any():
        raise ValueError('Revalued an unselected option')
    for i, h, p, a in zip(*np.nonzero(sets), strict=True):
        observed = brute(env, batch.g[i], batch.h[i, h], labels[i, h, 0], batch.q[i], pc[i], prob, p, a)
        errors.append(float(abs(observed - atoms[i, h, p, a]).max()))
    return errors


def check_clipping(adv, old, allowed, law, positive, negative, eps):
    # A deterministic test distribution crossing both clipping boundaries.
    q = np.array([0.52, 0.19, 0.26, 0.03])
    ratio = q / np.maximum(1e-20, old)
    x = ratio[:, None, None]
    y = np.clip(x, 1 - eps, 1 + eps)
    weights = old * allowed
    weights /= weights.sum()
    target = (weights[:, None, None] * law * np.minimum(x * adv, y * adv)).sum()
    split = (positive * np.minimum(1 + eps, ratio) + negative * np.maximum(1 - eps, ratio)).sum()
    return float(abs(target - split))


def trace(root):
    env = HarbourGraph(root, 'train')
    spec = env.spec
    manifest = read(root / 'frozen.json')
    if not read(root / 'replay.json')['exact']:
        raise ValueError('Run exact offline replay first')
    for path, sha in manifest['traces'].items():
        if digest(root / path) != sha:
            raise ValueError(f'Changed trace {path}')
    errors = []
    totals = Counter()
    max_clip = 0.0
    checks = 0
    example = None
    case_score = -1
    per_seed = {}
    for seed in spec['seeds']:
        check_actor(root, seed)
        base = root / str(seed)
        train = read(base / 'training.json')
        stats = Counter()
        for w in range(spec['windows']):
            folder = base / f'window{w:02}'
            incoming = read(folder / 'requests.json')
            batch = Batch(**{k: np.array(v) for k, v in incoming['contexts'].items()})
            election = read(folder / 'scores.json')['predictions']
            decisions = json.loads(gzip.decompress((folder / 'credit.json.gz').read_bytes()))
            with np.load(folder / 'rollouts.npz') as src:
                data = dict(src)
            for t, logs in enumerate(decisions):
                policy = Frozen(data['scout'][t], data['berth'][t])
                paths = {
                    k: data[k][t].astype(np.int64)
                    for k in ['initial', 'b', 'rb', 'ack', 'c', 'rc', 'word', 'a', 'target']
                }
                i, j, m = np.indices(paths['b'].shape)
                y = paths['target']
                paths['utility'] = (
                    env.hits[batch.g[i], y, paths['a']] - env.cost[paths['b']] - env.cost[paths['c']]
                )
                mask, law = data['partition'][t], data['atoms'][t]
                errors += check_atoms(env, batch, policy, y, mask, law)
                if not np.all(np.isin(mask.sum(-1), [0, 2, 3] if 'continuation' in spec else [0, 2])):
                    raise ValueError('Unexpected coarse event size')
                pi, pos, neg, counters = coefficients(paths, policy, mask, law, spec)
                step = train['steps'][w * spec['rounds_per_window'] + t]
                if not all(step[k] == v for k, v in counters.items()):
                    raise ValueError('Differing coefficient statistics')
                stats.update(counters)
                for ix, row in enumerate(logs):
                    for name in row['verified']:
                        if name not in election[ix]['chosen']:
                            raise ValueError('An unelected path was used')
                # Verify one draw in every reached (context, history, prefix) and export an example.
                peer = (paths['utility'].sum(-1, keepdims=True) - paths['utility']) / (spec['group'] - 1)
                for role in range(2):
                    prefix = np.zeros_like(i) if role == 0 else paths['rb'] + 1
                    act = paths['bc'[role]]
                    match = mask[i, j, prefix, act]
                    keys = np.stack([i[match], j[match], prefix[match]], 1)
                    _, first = np.unique(keys, axis=0, return_index=True)
                    for ix, h, k in np.argwhere(match)[first]:
                        p = prefix[ix, h, k]
                        at = (ix, h, k, role)
                        before_cost = spec['leg_cost'] * int(role == 1 and paths['b'][ix, h, k] != WAIT)
                        cost = before_cost + spec['leg_cost'] * np.arange(3)
                        delta = (np.arange(2)[:, None] - cost - peer[ix, h, k]) / spec['temperature']
                        diff = check_clipping(
                            delta, pi[at], mask[ix, h, p], law[ix, h, p], pos[at], neg[at], spec['clip']
                        )
                        max_clip = max(max_clip, diff)
                        checks += 1
                    if role != 0:
                        continue
                    # First seed only. Prefer joint and context claims on the same event,
                    # with at least one sampled conditional update under both histories.
                    if seed != spec['seeds'][0]:
                        continue
                    for ix, row in enumerate(logs):
                        if 'joint' not in row['verified'] or 'higher_b' not in row['verified']:
                            continue
                        if not match[ix].any(-1).all():
                            continue
                        pilot = incoming['pilots'][ix]
                        if pilot['y'] != y[ix, 0, 0]:
                            continue
                        action = pilot['b']
                        # Prefer equal physical readings and a clearly visible policy change.
                        score = int(batch.h[ix, 1] == (1 << action)) + int(mask[ix, 0, 0, action])
                        if score <= case_score:
                            continue
                        case_score = score
                        examples = []
                        for h in range(2):
                            r = int(np.where(match[ix, h])[0][0])
                            at = ix, h, r, 0
                            branches = law[ix, h, 0]
                            payout = np.arange(2)[:, None] - spec['leg_cost'] * np.arange(3)
                            values = (payout * branches).sum((-1, -2))
                            examples.append(
                                dict(
                                    history=int(batch.h[ix, h]),
                                    draw=r,
                                    old=pi[at].tolist(),
                                    sampled={k: float(v[ix, h, r]) for k, v in paths.items()},
                                    peer=float(peer[ix, h, r]),
                                    actions=np.where(mask[ix, h, 0])[0].tolist(),
                                    conditional_returns=[
                                        float(values[a]) if mask[ix, h, 0, a] else None for a in range(4)
                                    ],
                                    flight_minus_hold=float(values[action] - values[WAIT]),
                                    positive=pos[at].tolist(),
                                    negative=neg[at].tolist(),
                                )
                            )
                        example = dict(
                            seed=seed,
                            window=w,
                            step=t,
                            pair=ix,
                            geometry=env.keys[batch.g[ix]],
                            forecast=batch.q[ix].tolist(),
                            pilot=pilot,
                            forecast_at_nomination=election[ix],
                            verified_at_update=row,
                            examples=examples,
                        )
        stats.update(trajectories=train['trajectories'], pilots=train['probes'])
        totals.update(stats)
        per_seed[str(seed)] = dict(stats)
    if max(errors) > 1e-10 or max_clip > 1e-9 or not example:
        raise ValueError((max(errors), max_clip, case_score))
    seal(root / 'chain-example.json', example)
    summary = dict(
        verification=dict(
            branch_laws=len(errors),
            max_probability_error=max(errors),
            clipping_checks=checks,
            max_clipping_error=max_clip,
        ),
        total=dict(totals),
        per_seed=per_seed,
    )
    seal(root / 'checks.json', summary)
    print(summary['verification'], summary['total'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    torch.set_num_threads(1)
    trace(p.parse_args().root)
