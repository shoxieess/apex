"""Audit the complete controlled handoff without querying any remote service."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from uav_search.action_branch import fingerprint
from uav_search.branch_audit import check, dump
from uav_search.grpo_stage6 import read, scenario, write_json
from uav_search.grpo_stage8 import location, protocol
from uav_search.handoff_table import ARMS, table
from uav_search.mediation_grpo import distributions, load_frozen


def interval(values, draws):
    # Layout is the sampling unit. Preserve 12 A and 12 B senders in each draw.
    x = np.array(values, dtype=float)
    if not len(x) or len(x) % 2:
        raise ValueError('Expect alternating sender roles')
    rng = np.random.default_rng(81673)
    bootstrap = np.mean(
        [rng.choice(block, (draws, len(block)), replace=True).mean(1) for block in [x[::2], x[1::2]]], axis=0
    )
    return {
        'mean': float(x.mean()),
        'low': float(np.quantile(bootstrap, 0.025)),
        'high': float(np.quantile(bootstrap, 0.975)),
        'positive': int((x > 1e-7).sum()),
        'negative': int((x < -1e-7).sum()),
    }


def audit_images(folder, spec, t):
    d = t['data']
    layout = t['layout']
    saved = torch.load(folder / 'views.pt', weights_only=False)
    _task, opts, record = scenario(dict(spec, train=layout['seats']), 'train')
    origin = saved['fork']
    check(fingerprint(origin.state) == d['origin'], folder)
    s, r = layout['sender'], layout['receiver']
    images = []
    for name in ARMS:
        part = saved['sources'][name]
        event = d['sources'][name]
        check(event['action'] == layout['source'][name] and event['uav'] == s, folder)
        check(int((part['view'][4] >= 0).sum()) == event['commit']['voxels'], folder)
        images.append((event, part['frame']))
    for rep, frames in zip(d['outcomes'], saved['responses'], strict=True):
        for a in range(4):
            event = rep[str(a)]
            check(event['uav'] == r and event['action'] == a, folder)
            images.append((event, frames[a]))
    if layout['phase'] == 'test':
        check(d['plan'] == read(folder / 'plan.json'), folder)
        for label, e in d['live'].items():
            check(e['uav'] == r and e['action'] == d['plan']['choices'][label]['action'], folder)
            images.append((e, saved['live'][label]))
    for event, frame in images:
        n = event['uav']
        check(frame.uav_id == n and event['xyz'] == frame.position.tolist(), folder)
        sensor = event['sensors'][n]
        check(
            not sensor['reused']
            and sensor['fresh_digest'] == sensor['input_digest'] == hashlib.sha256(frame.png).hexdigest(),
            folder,
        )
        check(event['restore_error'] <= 1e-5 and max(event['waypoint_error_m'].values()) <= 2.5, folder)
        check(sensor['camera_m'] <= 0.15 and sensor['angle_deg'] <= 1.5, folder)
        check(
            event['blocked']
            or abs(math.dist(frame.position, origin.frames[n].position) - opts.step_m) < 1e-5,
            folder,
        )
        result = location(event['hit'], record['object_position'])
        check(
            result['error_m'] == event['error_m']
            and event['success'] == bool(result['success'] and not event['blocked']),
            folder,
        )
    return {
        'flights': len(images),
        'blocked': sum(bool(e['blocked']) for e, _ in images),
        'restore': max(e['restore_error'] for e, _ in images),
    }


@torch.no_grad()
def score_policy(t, actor, seed):
    states = t['states']
    p, q = distributions(actor, t)
    y = t['y']
    hidden = actor(states['hidden'])[t['r']].softmax(-1)
    probs = torch.cat((q, hidden[None]), 0)
    # Integrate exactly over the four measured actions instead of seeking
    # noise draws that happen to cross a categorical sampling boundary.
    values = probs @ y.T
    a, b, h = probs.argmax(-1).tolist()
    row = {
        'layout': t['layout']['id'],
        'seed': seed,
        'p_inward': float(p[0]),
        'inward': a,
        'outward': b,
        'hidden': h,
        'tv': float((q[0] - q[1]).abs().sum() / 2),
        'greedy_flip': int(a != b),
    }
    for j, name in enumerate((*ARMS, 'hidden')):
        row[name + '_value'] = float(values[j, 0])
        row[name + '_repeat'] = float(values[j, 1])
        row[name + '_probs'] = probs[j].tolist()
    row.update(
        effect=float(values[0, 0] - values[1, 0]),
        repeat_effect=float(values[0, 1] - values[1, 1]),
        vs_hidden=float(values[0, 0] - values[2, 0]),
        repeat_vs_hidden=float(values[0, 1] - values[2, 1]),
        greedy_delta=int(y[0, a] - y[0, b]),
        replicated_delta=int(y[1, a] - y[1, b]),
    )
    plan = t['data']['plan']
    if seed == plan['seed']:
        for name, decision in plan['choices'].items():
            k = 'inward' if name == 'rescue' else name
            check(
                decision['action'] == row[k]
                and decision['p'] == row[k + '_probs']
                and decision['state'] == fingerprint(states[k]),
                row['layout'],
            )
    return row


def path_evidence(live, y, blocked):
    a, b, h, z = [live[k]['action'] for k in ('inward', 'outward', 'hidden', 'rescue')]
    hit, miss, null, recover = [live[k]['success'] for k in ('inward', 'outward', 'hidden', 'rescue')]
    chain = bool(not blocked and a != b and hit and not miss and z == a and recover)
    strict = bool(chain and a != h and not null and all(rep[a] and not rep[b] and not rep[h] for rep in y))
    return {
        'live_flip': a != b,
        'live_inward': hit,
        'live_outward': miss,
        'live_hidden': null,
        'live_rescue': recover,
        'chain': chain,
        'strict': strict,
        'live_gain': int(hit) - int(miss),
    }


def summarize_layout(t, results, checks):
    d = t['data']
    live = d['live']
    row = dict(layout=t['layout']['id'], sender=t['layout']['sender'], seed=d['plan']['seed'], **checks)
    for k in (
        'inward_value',
        'outward_value',
        'hidden_value',
        'inward_repeat',
        'outward_repeat',
        'hidden_repeat',
        'effect',
        'repeat_effect',
        'vs_hidden',
        'repeat_vs_hidden',
        'tv',
        'greedy_delta',
        'replicated_delta',
    ):
        row[k] = float(np.mean([res[k] for res in results]))
    row.update(path_evidence(live, t['y'].tolist(), checks['blocked']))
    row.update(
        no_provider_hit=not any(e['hit'] for e in d['sources'].values()),
        no_initial_hit=not any(e['hit'] for e in d['initial_hits'].values()),
        same_labels=int((t['y'][0] == t['y'][1]).sum()),
        map_changed=not torch.equal(t['states']['inward'], t['states']['outward']),
        any_success=bool(t['y'][0].any()),
    )
    for name, e in live.items():
        row[name + '_choice'] = e['action']
        row[name + '_error_m'] = e['error_m']
    return row


def audit(root):
    spec, layouts = protocol(root)
    actors = {s: load_frozen(root, spec, s) for s in spec['seeds']}
    rows, policies = [], []
    totals = {'train_flights': 0, 'test_flights': 0, 'blocked': 0, 'restore_max': 0.0, 'retries': 0}
    for layout in layouts:
        folder = root / layout['id']
        t = table(folder, spec)
        check(layout == t['layout'], folder)
        info = audit_images(folder, spec, t)
        totals[layout['phase'] + '_flights'] += info['flights']
        totals['blocked'] += info['blocked']
        totals['restore_max'] = max(totals['restore_max'], info['restore'])
        totals['retries'] += t['data']['retries']
        if layout['phase'] == 'train':
            continue
        scores = [score_policy(t, actor, seed) for seed, actor in actors.items()]
        rows.append(summarize_layout(t, scores, info))
        policies.extend(scores)
    summary = {'counts': totals, 'layouts': len(rows), 'policies': len(policies)}
    for k in (
        'effect',
        'repeat_effect',
        'vs_hidden',
        'repeat_vs_hidden',
        'live_gain',
        'greedy_delta',
        'replicated_delta',
    ):
        summary[k] = interval([r[k] for r in rows], spec['resamples'])
    for k in (
        'inward_value',
        'outward_value',
        'hidden_value',
        'inward_repeat',
        'outward_repeat',
        'hidden_repeat',
        'tv',
    ):
        summary[k] = float(np.mean([r[k] for r in rows]))
    for k in (
        'same_labels',
        'map_changed',
        'any_success',
        'no_provider_hit',
        'no_initial_hit',
        'live_flip',
        'live_inward',
        'live_outward',
        'live_hidden',
        'live_rescue',
        'chain',
        'strict',
    ):
        summary[k] = sum(int(r[k]) for r in rows)
    summary['strict_without_early_hit'] = sum(
        r['strict'] and r['no_initial_hit'] and r['no_provider_hit'] for r in rows
    )
    summary['greedy_flips'] = sum(r['greedy_flip'] for r in policies)
    summary['by_seed'] = {
        s: float(np.mean([r['effect'] for r in policies if r['seed'] == s])) for s in actors
    }
    summary['by_sender'] = {n: float(np.mean([r['effect'] for r in rows if r['sender'] == n])) for n in 'AB'}
    dump(root / 'layouts.csv', rows)
    dump(root / 'policies.csv', policies)
    write_json(root / 'audit.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    audit(parser.parse_args().root)
