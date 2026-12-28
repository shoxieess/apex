"""Independent reacquisition of both scout maps with a more distant provider. Frozen stage-eight policies."""

import argparse
import asyncio
import os
from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.apex_branch_map import ApexInference
from uav_search.branch_audit import check, dump
from uav_search.fleet_airsim import configure_scene
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read, scenario, write_json
from uav_search.grpo_stage8 import HandoffFlight, protocol
from uav_search.handoff_table import table
from uav_search.mediation_audit import audit_images, score_policy, summarize_layout
from uav_search.mediation_grpo import digest, load_frozen


def repeat_rows():
    rng = np.random.default_rng(880121)
    rows = []
    for i in range(10):
        sign = 1 if i % 2 else -1
        yaw = [90, -90, 180, 90, -90][i % 5]
        seats = [
            [-90.0 + float(rng.uniform(-1, 1)), 149.0 + float(rng.uniform(-1, 1)), yaw],
            [-72.0 + float(rng.uniform(-1, 1)), float(rng.uniform(175.5, 177.3)), -90 + sign * 90],
        ]
        row = {
            'phase': 'test',
            'sender': 'B',
            'receiver': 'A',
            'seats': seats,
            'seed': int(rng.integers(1000, 1000000)),
            'source': {'inward': 1 if sign == 1 else 2, 'outward': 2 if sign == 1 else 1},
            'order': rng.permutation(['inward', 'outward']).tolist(),
            'moves': rng.permutation(4).tolist(),
        }
        rows.append(dict(row, id=f'far-{i:02}'))
    return rows + [
        dict(row, id=row['id'].replace('far', 'repeat'), order=row['order'][::-1], moves=row['moves'][::-1])
        for row in rows
    ]


def plan(root):
    spec, _ = protocol(root)
    data = {
        'frozen': digest(root / 'frozen.json'),
        'layouts': repeat_rows(),
        'scope': 'Supplement after the initial 24 layouts. B scouts from a more distant launch. No model updates.',
        'criterion': 'Count strict chains with no initial hit by either aircraft and no hit on either scout action. Require this on both independent scene launches for a replicated chain. Keep every assigned layout.',
    }
    path = root / 'repeat_plan.json'
    if path.exists():
        check(read(path) == data, path)
    else:
        write_json(path, data)
    return spec, data['layouts']


def collect(root, spec, layout, detector):
    folder = root / layout['id']
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'settings.json'
    task, options, record = scenario(dict(spec, train=layout['seats']), 'train')
    actor = DirectionalGRPO(task, 0, 0.05)
    for attempt in range(4):
        port = 44830 + attempt
        os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(port))
        settings = configure_scene(read(config.ROOT / 'settings.json'), task, port)
        # Keep the simulator takeoff pad clear of the pier. Only the local RPC
        # origin is changed. The preassigned airborne survey coordinates remain fixed.
        settings['Vehicles']['SearchB'].update(X=-72.0, Y=171.0)
        for cap in settings['CameraDefaults']['CaptureSettings']:
            side = 512 if cap['ImageType'] == 0 else 256
            cap.update(Width=side, Height=side, FOV_Degrees=90)
        write_json(path, dict(settings, LocalHostIp='127.0.0.1'))
        try:
            with (folder / 'simulator.log').open('a') as log, launch_episode(path, log, record['map']):
                flight = HandoffFlight(
                    task, options, detector, actor, record['object_position'], spec['step_seconds']
                )
                flight.vehicles['B'].offset = np.array([-72.0, 171.0, 0.0])
                data, saved = asyncio.run(flight.obtain(layout, spec, folder))
            torch.save(saved, folder / 'views.pt')
            write_json(folder / 'flight.tmp', dict(data, retries=attempt))
            (folder / 'flight.tmp').replace(folder / 'flight.json')
            break
        except Exception as exc:
            print('Interrupted', folder, type(exc).__name__, str(exc)[:170], flush=True)
            if attempt == 3 or isinstance(exc, (ValueError, TypeError, KeyError, AttributeError)):
                raise


def run(root, audit_only):
    spec, rows = plan(root)
    actors = {s: load_frozen(root, spec, s) for s in spec['seeds']}
    detector = None
    summary = []
    for row in rows:
        folder = root / row['id']
        if not (folder / 'flight.json').exists():
            if audit_only:
                raise ValueError(folder)
            if detector is None:
                detector = ApexInference()
            collect(root, spec, row, detector)
        t = table(folder, spec)
        check(t['layout'] == row, folder)
        info = audit_images(folder, spec, t)
        scores = [score_policy(t, actor, s) for s, actor in actors.items()]
        result = summarize_layout(t, scores, info)
        result['eligible'] = result['no_initial_hit'] and result['no_provider_hit']
        result['confirmed'] = result['strict'] and result['eligible']
        summary.append(result)
        print(folder, result['eligible'], result['strict'], result['confirmed'], flush=True)
    dump(root / 'repeat.csv', summary)
    counts = []
    for part in (summary[:10], summary[10:]):
        totals = {
            k: sum(int(r[k]) for r in part)
            for k in (
                'flights',
                'blocked',
                'eligible',
                'chain',
                'strict',
                'confirmed',
                'live_flip',
                'live_inward',
                'live_outward',
                'live_hidden',
                'live_rescue',
            )
        }
        totals['effect'] = float(np.mean([r['effect'] for r in part]))
        counts.append(totals)
    pairs = list(zip(summary[:10], summary[10:], strict=True))
    both = {k: [a['layout'] for a, b in pairs if a[k] and b[k]] for k in ['eligible', 'strict', 'confirmed']}
    write_json(root / 'repeat_audit.json', {'counts': counts, 'both': both})
    print(counts, both)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.audit_only)
