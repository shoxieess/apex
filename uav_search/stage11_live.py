"""Paired AirSim flights with optional post-hoc action interventions. Only the RF returns are simulated by the task."""

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from uav_search import config
from uav_search.apex_branch_map import ApexInference
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read
from uav_search.grpo_stage8 import HandoffFlight
from uav_search.grpo_stage11 import load_model
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage10_scene import NAMES, point, prepare, scene, setup
from uav_search.stage11_task import Search, score_hit
from uav_search.waypoint_branch import ViewBank


async def arm(folder, f, search, actor, need, record, case=None, force=False):
    w = search.world
    idx, targets = case or (0, (0, 1))
    layout = search.layouts[idx]
    poses = {
        n: (point(c, (v % 64) // 4), 90.0 * (v % 4))
        for n, c, v in zip(NAMES, w.centres, layout.start, strict=True)
    }
    f.detector = ViewBank(f.primary_bank.base)
    numbers = dict.fromkeys(NAMES, 0)
    await f.write_poses(poses)
    await f.hold_heading({n: p[1] for n, p in poses.items()}, 1.5)
    frames, record['initial'] = await f.observe(0, poses, numbers)
    prior = layout.prior(targets, need)
    prob = actor.scan(torch.tensor(layout.scout_input(prior))).softmax(-1).detach()
    j = int(prob.argmax())
    if force:
        j = 1 - j
    scan = layout.relays[j]
    record.update(
        layout=idx,
        forced=force,
        targets=targets,
        start=layout.start,
        prior=prior,
        recipient=j,
        relays=layout.relays,
        scan=scan,
        policy=prob.tolist(),
        steps=[],
    )
    route = []
    codes = list(layout.start)
    for t in range(1 + search.spec['legs']):
        actions = [None, None, scan] if not t else [route[0][t - 1], route[1][t - 1], None]
        cmd = {
            n: None if a is None else SimpleNamespace(action=a) for n, a in zip(NAMES, actions, strict=True)
        }
        event = dict(tick=t, actions=actions)
        record['steps'].append(event)
        print('flight', need, t, actions, flush=True)
        moves, frames, violation, _ = await f.advance(frames, cmd, numbers, event)
        if violation:
            record.update(result='safety', reason=violation)
            return
        event['moves'] = [move[1] for move in moves]
        if any(m['blocked'] for m in event['moves']):
            record.update(result='safety', reason='blocked')
            return
        for k, n in enumerate(NAMES):
            if actions[k] is not None:
                codes[k] = int(w.move[codes[k], actions[k]])
            if (
                codes[k] < 0
                or not np.allclose(frames[n].position, point(w.centres[k], (codes[k] % 64) // 4))
                or not np.isclose((frames[n].yaw_deg - 90 * (codes[k] % 4) + 180) % 360, 180)
            ):
                raise ValueError('Off graph')
            (folder / f'{need}-{t}-{n}.png').write_bytes(frames[n].png)
        if t == 0:
            # Only the relay actually visited returns its reading.
            delivered = [0.0, 0.0]
            delivered[j] = layout.packet(targets, j)
            p = list(layout.start[:2])
            signal = torch.tensor(list(zip(prior, delivered, strict=True)))[None, None]
            logits, _ = actor.fly(
                torch.from_numpy(search.charts[p])[None], torch.from_numpy(search.mask[p])[None], signal
            )
            selected = logits[0, 0].argmax(-1).tolist()
            route = [search.routes[v][a][1] for v, a in zip(p, selected, strict=True)]
            record.update(delivered=delivered, routes=route, selected=selected)
    hits = [f.detector.locate({n: frames[n]}, f.task.detector_labels[0]) for n in 'AB']
    correct = [score_hit(h, k, search.spec) for h, k in zip(hits, targets, strict=True)]
    record.update(hits=hits, correct=correct, result='success' if all(correct) else 'failure')


async def fly(folder, f, search, model, case):
    try:
        await f.both('start')
        for n, v in f.vehicles.items():
            await f.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await f.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
        await f.both('hover')
        await f.pause(True)
        for run in range(4 if case else 2):
            force = run >= 2
            need = run % 2
            dest = folder / ('opposite' if force else 'policy') if case else folder
            dest.mkdir(exist_ok=True)
            record = dict(need=need, result='incomplete')
            try:
                await arm(dest, f, search, model, need, record, case, force)
            finally:
                atomic(dest / f'flight-{need}.json', record)
            print(need, record['result'], flush=True)
            if record['result'] == 'safety':
                break
    finally:
        await f.close()


def choose_example(root):
    import csv
    from collections import Counter

    with (root / 'evaluation.csv').open() as f:
        counts = Counter(
            (int(x['layout']), (int(x['a_target']), int(x['b_target'])))
            for x in csv.DictReader(f)
            if x['strict_reversal'] == 'True' and x['need'] == '0' and x['a_target'] != x['b_target']
        )
    return min(k for k, count in counts.items() if count == len(read(root / 'protocol.json')['model_seeds']))


def execute(root, example):
    search = Search(root, 'test')
    seed = str(search.spec['model_seeds'][0])
    path = root / seed / 'actor.pt'
    if digest(path) != read(root / 'frozen.json')[seed]:
        raise ValueError('Policy changed')
    model = load_model(path)
    spec = read(config.ROOT / search.spec['source'] / 'protocol.json')
    task, options, record = scene(spec, 'test')
    case = choose_example(root) if example else None
    folder = root / ('live_example' if case else 'live')
    folder.mkdir(exist_ok=False)
    settings = setup(folder, spec, task)
    detector = ApexInference()
    with (folder / 'simulator.log').open('a') as log, launch_episode(settings, log, spec['scene']):
        f = HandoffFlight(
            task, options, detector, DirectionalGRPO(task, 0, 0.05), record['object_position'], 12.0
        )
        prepare(f, spec)
        if example:
            for v in f.vehicles.values():
                v.translation_speed_mps = 1.4
        asyncio.run(fly(folder, f, search, model, case))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--example', action='store_true')
    args = parser.parse_args()
    execute(args.root, args.example)
