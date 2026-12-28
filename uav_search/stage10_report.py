"""Trace verified training preferences and audit all eligible directed edges on frozen greedy paths."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage8 import location
from uav_search.grpo_stage10 import source_hashes
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage10_credit import Proposal, verify
from uav_search.stage10_policy import (
    TURNS,
    Rollouts,
    World,
    evaluate,
    initial,
    load_actor,
    starts,
)
from uav_search.stage10_scene import NAMES, scene


def save_rows(path, rows):
    with path.open('w', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def flatten(item):
    e = item['edge']
    delta = item['interaction']
    net = item['net_interaction']
    row = dict(
        episode=e['episode'],
        step=e['tick'] + 1,
        sender=NAMES[e['s']],
        receiver=NAMES[e['r']],
        move=TURNS[e['a']],
        alternative=TURNS[e['alt']],
        interaction=delta,
        team_interaction=net,
        gated=bool(abs(delta) > 1e-5 and delta * net > 0),
    )
    for k, cond in zip(['full', 'thin'], item['conditions'], strict=True):
        actual, removed, alt = cond['samples']
        row.update({k + '_' + m: cond[m] for m in ['g', 'd', 'net', 'credit']})
        row[k + '_value'] = actual['value']
        row[k + '_withdraw'] = removed['value']
        row[k + '_replace'] = alt['value']
        row[k + '_switch'] = bool(np.argmax(actual['p']) != np.argmax(removed['p']))
        row[k + '_tv'] = float(np.abs(np.subtract(actual['p'], removed['p'])).sum() / 2)
    return row


def summarize(rows):
    return dict(
        edges=len(rows),
        directions=Counter(x['sender'] + '->' + x['receiver'] for x in rows),
        paired_terms=sum(r['gated'] for r in rows),
        abs_interaction_ge_1pp=sum(abs(r['interaction']) >= 0.01 for r in rows),
        **{
            h: dict(
                positive=sum(r[h + '_credit'] > 0 for r in rows),
                negative=sum(r[h + '_credit'] < 0 for r in rows),
                useful=sum(r[h + '_g'] >= 0.01 and r[h + '_d'] >= 0.01 and r[h + '_net'] > 0 for r in rows),
                switched=sum(r[h + '_switch'] for r in rows),
                changed_distribution=sum(r[h + '_tv'] > 1e-5 for r in rows),
            )
            for h in ['full', 'thin']
        },
    )


def training(base):
    rows = []
    stats = Counter()
    for folder in (base, base / 'focus'):
        spec = read(folder / 'protocol.json')
        for i in range(spec['rounds']):
            loc = folder / f'round-{i:02}'
            u = read(loc / 'update.json')
            scores = read(loc / 'scores.json')['scores'] if u['pool'] else {}
            stats.update(
                rounds=1,
                episodes=len(u['runs']),
                actions=u['actions'],
                scores=len(scores),
                proposals=len(u['pool']),
                updates=len(u['stats']['epochs']),
            )
            stats.update(r['result'] for r in u['runs'])
            for rec in u['verified']:
                idx = u['pool'].index(rec['edge'])
                row = flatten(rec)
                a, b = [scores[f'{idx}-{j}']['score'] for j in (0, 1)]
                rows.append(
                    dict(folder=str(loc.relative_to(base)), candidate=idx, jev_full=a, jev_thin=b, **row)
                )
    save_rows(base / 'credits.csv', rows)
    summary = dict(**stats, **summarize(rows))
    atomic(base / 'training_summary.json', summary)
    return summary


def check_data(base, spec):
    all_keys = set()
    result = {}
    for split in ('train', 'test'):
        ref = scene(spec, split)[2]['object_position']
        checks = []
        for i in range(64):
            data = read(base / split / f'{i:02}.json')
            for n in NAMES:
                v = data[n]
                key = (*v['xyz'], v['yaw'])
                check = v['check']
                if (
                    key in all_keys
                    or check['reused']
                    or check['fresh_digest'] != digest(base / split / f'{i:02}-{n}.png')
                ):
                    raise ValueError('Duplicate or corrupt image')
                if location(v['terminal']['hit'], ref) != v['terminal']:
                    raise ValueError('Localization mismatch')
                checks.append(check)
                all_keys.add(key)
        result[split] = dict(
            views=len(checks),
            max_camera_m=max(v['camera_m'] for v in checks),
            max_angle=max(v['angle_deg'] for v in checks),
            navigable=(World(base, spec, split).valid.reshape(3, 64).sum(1) // 4).tolist(),
        )
    return result


def audit_paths(base, spec, world, model, runs):
    engine = Rollouts(world, model)
    rng = np.random.default_rng(spec['test_seed'] + 1)
    rows = []
    records = []
    for e, run in enumerate(runs):
        ep = engine.play(initial(tuple(run['start'])), None, greedy=True)
        for t, (state, acts, post) in enumerate(ep[0][:-1]):
            for s, msg in enumerate(post.poses):
                p = engine.policy(state)[0][s]
                options = [int(a) for a in np.flatnonzero(p) if a != acts[s]]
                if not options or not world.data[msg] or any(x[s] == msg for x in state.log):
                    continue
                for r in range(3):
                    if r == s:
                        continue
                    c = Proposal(e, t, s, r, acts[s], max(options, key=lambda a: p[a]), 0.0)
                    rec, _ = verify(engine, c, ep, spec, rng)
                    records.append(rec)
                    row = flatten(rec)
                    p2 = engine.policy(c.states(ep, True)[0])[0][s]
                    row.update(
                        sender_shift=float(np.log(p2[c.a] / p2[c.alt]) - np.log(p[c.a] / p[c.alt])),
                        sender_switch=bool(p2.argmax() != c.a),
                    )
                    _, withdrawn = engine.play(c.ablate(post), None, greedy=True)
                    row.update(
                        factual=run['result'],
                        withdrawn=withdrawn['result'],
                        reward_delta=run['reward'] - withdrawn['reward'],
                    )
                    rows.append(row)
    save_rows(base / 'holdout_edges.csv', rows)
    atomic(base / 'focus' / 'edges.json', records)
    return dict(
        **summarize(rows),
        episodes_with_edges=len({r['episode'] for r in rows}),
        sender_switches=sum(r['sender_switch'] for r in rows),
        helped=sum(r['factual'] == 'correct' and r['withdrawn'] != 'correct' for r in rows),
        harmed=sum(r['factual'] != 'correct' and r['withdrawn'] == 'correct' for r in rows),
        changed_reward=sum(r['reward_delta'] != 0 for r in rows),
        sender_aligned=sum(r['gated'] and r['sender_shift'] * r['interaction'] > 0 for r in rows),
    )


def check_flight(base, spec, model, data, label, index):
    from uav_search.stage10_policy import State

    folder = base / 'focus' / label
    flight = read(folder / 'flight.json')
    if flight['start'] != data['runs'][index]['start'] or flight['actor'] != data['actor']:
        raise ValueError('Flight mismatch')
    world = World(base, spec, 'test', geometry_only=True)
    state = initial(tuple(flight['start']))
    drift = []
    images = 0
    for step in flight['steps']:
        if step['poses'] != list(state.poses):
            raise ValueError('Flight path mismatch')
        for v, msg in zip(state.poses, step['messages'], strict=True):
            world.insert(v, msg)
        with torch.no_grad():
            probs = model(torch.from_numpy(world.features(state)))[0].softmax(-1).numpy()
        if not np.allclose(probs, step['probabilities']) or step['actions'] != probs.argmax(1).tolist():
            raise ValueError('Cannot reproduce flight action')
        dest = tuple(int(x) for x in world.move[list(state.poses), step['actions']])
        state = State(dest, (*state.log, dest))
        drift.extend(step.get('waypoint_error_m', {}).values())
    for t, checks in enumerate(
        [flight['initial']] + [s['sensors'] for s in flight['steps'] if 'sensors' in s]
    ):
        for n, c in checks.items():
            path = folder / f'{t:02}-{n}.png'
            if path.exists():
                if c['reused'] or digest(path) != c['fresh_digest']:
                    raise ValueError('Reused or corrupt flight image')
                images += 1
    winner = flight.get('winner')
    error = flight['steps'][-1]['terminal'][winner]['error_m'] if winner else None
    return dict(
        index=index,
        steps=len(flight['steps']),
        result=flight['result'],
        winner=winner,
        error_m=error,
        max_correction_m=max(drift, default=None),
        fresh_images=images,
    )


def report(base):
    root = base / 'focus'
    spec = read(root / 'protocol.json')
    data = read(root / 'evaluation.json')
    if data['actor'] != digest(root / 'actor.pt') or data['test'] != source_hashes(base, 'test'):
        raise ValueError('Frozen inputs changed')
    world = World(base, spec, 'test')
    model = load_actor(root / 'actor.pt')
    runs = evaluate(world, model, starts(spec['test_seed'], spec['test_starts'], world))
    if json.loads(json.dumps(runs)) != data['runs']:
        raise ValueError('Greedy replay mismatch')
    summary = dict(
        actor=data['actor'],
        images=check_data(base, spec),
        train=training(base),
        holdout=dict(
            episodes=len(runs),
            results=Counter(r['result'] for r in runs),
            mean_ticks=float(np.mean([r['ticks'] for r in runs])),
            first_step=sum(r['ticks'] == 1 for r in runs),
            winners=Counter(NAMES[r['winner']] for r in runs if r['result'] == 'correct'),
            edges=audit_paths(base, spec, world, model, runs),
        ),
    )
    for label in ('live', 'live_multistep'):
        if (root / label / 'flight.json').exists():
            index = 0 if label == 'live' else next(i for i, r in enumerate(runs) if r['ticks'] > 1)
            summary[label] = check_flight(base, spec, model, data, label, index)
    atomic(base / 'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report(args.root)
