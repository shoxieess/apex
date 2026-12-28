"""Audit archived RGB-D exposures, decentralized decisions and fresh online localizations."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_live import choose
from uav_search.stage13_report import check_actor, csv_rows
from uav_search.stage13_scene import (
    NAMES,
    BoatFinder,
    localize,
    position,
    read_mast,
    registry,
)
from uav_search.stage13_task import WAIT, HarbourGraph, protocol, put


def check_images(folder, frames, checks, tag):
    if set(frames) != set(NAMES):
        raise ValueError('Missing aircraft')
    for n, frame in frames.items():
        value = checks[n]
        if (
            value['reused']
            or value['fresh_digest'] != value['input_digest']
            or digest(folder / f'{tag}-{n}.png') != hashlib.sha256(frame.png).hexdigest()
            or digest(folder / f'{tag}-{n}.png') != value['fresh_digest']
        ):
            raise ValueError(f'Wrong exposure {folder} {tag} {n}')
        if max(value['body_m'], value['camera_m']) > 0.15 or value['angle_deg'] > 1.5:
            raise ValueError('Unsettled camera')


def check_terminal(detector, frame, layout, spec, cached):
    current = localize(detector, frame, layout, spec)
    if bool(cached['hit']) != bool(current['hit']) or cached['success'] != current['success']:
        raise ValueError('Changed DINO outcome')
    if not current['hit']:
        return 0.0
    discrepancy = math.dist(cached['hit']['point_ned'], current['hit']['point_ned'])
    if discrepancy > 1e-4:
        raise ValueError('Projection mismatch')
    return discrepancy


def graph(root, detector):
    checks = channel = 0
    deltas = []
    signatures = {}
    for split in ('train', 'test'):
        env = HarbourGraph(root, split)
        for i, layout in enumerate(env.layouts):
            for y, row in enumerate(env.views[i]):
                folder = env.source / 'views' / env.keys[i] / str(y)
                for j in range(6):
                    file = folder / f'{j}.pt'
                    signatures[f'{env.keys[i]}/{y}/{j}'] = digest(file)
                    data = torch.load(file, weights_only=False)
                    if (data['key'], data['target'], data['index']) != (env.keys[i], y, j):
                        raise ValueError('Swapped scene')
                    frames = data['frames']
                    if data['checks'] != row['checks'][j]:
                        raise ValueError('Changed camera metadata')
                    check_images(folder, frames, row['checks'][j], j)
                    checks += 3
                    for n in NAMES:
                        leg = j % 4 if n == 'A' else j % 3
                        pos, yaw = position(layout, n, leg, 4 if j < 3 or n == 'A' else 1.0)
                        if not np.allclose(frames[n].position, pos) or abs(frames[n].yaw_deg - yaw) > 1e-4:
                            raise ValueError('Corrupt frame pose')
                        if n != 'A':
                            if read_mast(frames[n], layout['slots'][n][leg], env.scene_spec) != row[n][j]:
                                raise ValueError('Changed sensor reading')
                            channel += 1
                        elif j < 4:
                            deltas.append(
                                check_terminal(
                                    detector, frames[n], layout, env.scene_spec, row['terminal'][j]
                                )
                            )
            print('rechecked', env.keys[i], flush=True)
    seal(root / 'exposure-digests.json', signatures)
    meta = dict(frames=checks, mast_decodings=channel, detector_calls=len(deltas), max_change_m=max(deltas))
    seal(root / 'exposure-audit.json', meta)
    print(meta, flush=True)


def live(root, detector, folder):
    spec, scenes = registry(root)
    plan = protocol(root)['live']
    layout = scenes[plan['geometry']]
    model = check_actor(root, plan['seed'])
    schedule = read(folder / 'schedule.json')
    records = read(folder / 'flights.json')
    if schedule['plan'] != plan or len(records) != len(schedule['runs']):
        raise ValueError('Wrong flight schedule')
    seen = set()
    metrics = []
    deltas = []

    def fresh(dest, name, checks):
        f = torch.load(dest / f'{name}.pt', weights_only=False)
        check_images(dest, f, checks, name)
        seen.add((dest, name))
        return f

    for expected, row in zip(schedule['runs'], records, strict=True):
        if row['result'] not in ['success', 'failure'] or len(row['steps']) != 3:
            raise ValueError('Incomplete trial')
        if any(expected[k] != row[k] for k in ('case', 'target', 'history', 'uniforms', 'actor')):
            raise ValueError('Changed mission')
        if row['actor'] != digest(root / str(plan['seed']) / 'actor.pt'):
            raise ValueError('Actor mismatch')
        y = row['target']
        group = folder / f'target{y}'
        dest = group / row['case']
        if read(dest / 'flight.json') != row:
            raise ValueError('Different online record')
        word = 0
        for key, event in read(group / 'survey.json').items():
            frames = fresh(group, f'archive{key}', event['checks'])
            leg = layout['axes']['B'].index(int(key))
            value = read_mast(frames['B'], layout['slots']['B'][leg], spec)
            if value != event['measurement'] or leg != event['leg']:
                raise ValueError('Prior mismatch')
            if row['history'] & (1 << int(key)):
                word = put(word, int(key), value['bit'])
        fresh(dest, 'start', row['initial'])
        motion = []
        corrections = []
        for t, event in enumerate(row['steps']):
            n = 'BCA'[t]
            choice, prob = choose(model, plan['links'], t, word)
            if (event['tick'], event['uav'], event['prior_word'], event['action']) != (t, n, word, choice):
                raise ValueError('Flight not generated by the frozen policy')
            if not np.allclose(prob, event['probs'], atol=1e-6):
                raise ValueError('Changed online policy distribution')
            leg = choice if t == 2 else None if choice == WAIT else layout['axes'][n].index(choice)
            if leg != event['turn_index']:
                raise ValueError('Different flight direction')
            frames = fresh(dest, f'step{t}', event['sensors'])
            for i, m in enumerate(event['moves']):
                if m['blocked'] or (m['moved_m'] > 1) != (leg is not None and NAMES[i] == n):
                    raise ValueError('Invalid movement')
                if m['moved_m'] > 0:
                    motion.append(m['moved_m'])
            corrections.extend(event['waypoint_error_m'].values())
            if leg is not None:
                p, yaw = position(layout, n, leg, 4.0)
                if (
                    math.dist(frames[n].position, p) > 1e-4
                    or abs((frames[n].yaw_deg - yaw + 180) % 360 - 180) > 1e-4
                ):
                    raise ValueError('Wrong waypoint')
            if t < 2 and leg is not None:
                value = read_mast(frames[n], layout['slots'][n][leg], spec)
                arrived = plan['links'][t][choice] > row['uniforms'][t] and value['bit'] is not None
                if value != event['reading'] or event['delivered'] != arrived:
                    raise ValueError('Radio log mismatch')
                if arrived:
                    word = put(word, choice, value['bit'])
            if word != event['word_after']:
                raise ValueError('Wrong packet provenance')
        result = row['terminal']
        if (row['result'] == 'success') != result['success'][y] or (choice == y) != row['berth_correct']:
            raise ValueError('Changed end result')
        deltas.append(check_terminal(detector, frames['A'], layout, spec, result))
        metrics.append(
            dict(
                target=y,
                history=row['history'],
                b=row['steps'][0]['action'],
                c=row['steps'][1]['action'],
                route=choice,
                berth_ok=choice == y,
                localized=result['success'][y],
                error_m=result['errors'][y],
                legs=len(motion) - 1,
                max_drift=max(corrections),
                distance=sum(motion),
            )
        )
    summary = dict(
        frames=len(seen) * 3,
        cases=len(metrics),
        routes_correct=sum(d['berth_ok'] for d in metrics),
        success=sum(d['localized'] for d in metrics),
        max_drift_m=max(d['max_drift'] for d in metrics),
        max_dino_change_m=max(deltas),
        interrupted=len(list(folder.glob('target*/h*-interrupted*'))),
    )
    seal(folder / 'verification.json', summary)
    csv_rows(folder / 'results.csv', metrics)
    print(folder, summary, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--live-only', action='store_true')
    args = p.parse_args()
    finder = BoatFinder()
    if not args.live_only:
        graph(args.root, finder)
    for name in ['live', 'live_loss']:
        if (args.root / name / 'flights.json').exists():
            live(args.root, finder, args.root / name)
