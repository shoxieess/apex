"""One synchronized flight using the frozen actor and fresh AirSim images at a fixed holdout start."""

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from uav_search.apex_branch_map import ApexInference, SemanticMap
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read
from uav_search.grpo_stage8 import location
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage10_maps import clusters
from uav_search.stage10_policy import State, World, initial, load_actor, starts
from uav_search.stage10_scene import NAMES, point, prepare, protocol, scene, setup
from uav_search.waypoint_branch import WaypointFlight


async def run(folder, f, world, actor, reference, report):
    spec = world.spec
    state = initial(tuple(report['start']))
    poses = {
        n: (point(c, (v % 64) // 4), 90.0 * (v % 4))
        for n, c, v in zip(NAMES, world.centres, state.poses, strict=True)
    }
    numbers = dict.fromkeys(NAMES, 0)
    seen = set()
    try:
        await f.both('start')
        for n, v in f.vehicles.items():
            await f.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await f.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
        await f.both('hover')
        await f.pause(True)
        await f.write_poses(poses)
        await f.hold_heading({n: p[1] for n, p in poses.items()}, 1.5)
        frames, report['initial'] = await f.observe(0, poses, numbers)
        for t in range(spec['ticks'] + 1):
            for n, frame in frames.items():
                (folder / f'{t:02}-{n}.png').write_bytes(frame.png)
            if t:
                measurements = {
                    n: location(f.detector.locate({n: frame}, f.task.detector_labels[0]), reference)
                    for n, frame in frames.items()
                }
                report['steps'][-1]['terminal'] = measurements
                hits = [(v['hit']['confidence'], n) for n, v in measurements.items() if v['hit']]
                if hits:
                    _, n = max(hits)
                    report.update(result='correct' if measurements[n]['success'] else 'wrong', winner=n)
                    break
            if t == spec['ticks']:
                report.update(result='timeout')
                break
            # Lock the first received semantic packet per pose, preserving the content of older receipts.
            mem = SemanticMap(f.task)
            desc = await mem.commit(f.detector, f.task, frames, dict.fromkeys(NAMES, str(t)), t * f.seconds)
            for view in mem.views:
                code = state.poses[NAMES.index(view[1])]
                if code not in seen:
                    world.insert(code, clusters(view, spec['origin']))
                    seen.add(code)
            with torch.no_grad():
                prob = actor(torch.from_numpy(world.features(state)))[0].softmax(-1).numpy()
            actions = prob.argmax(1).tolist()
            dest = tuple(int(d) for d in world.move[list(state.poses), actions])
            if min(dest) < 0:
                raise ValueError('Invalid planned route')
            event = dict(
                tick=t,
                poses=state.poses,
                actions=actions,
                probabilities=prob.tolist(),
                messages=[world.data[p] for p in state.poses],
                descriptions=desc,
            )
            report['steps'].append(event)
            print('Taking step', t + 1, state.poses, actions, flush=True)
            cmd = {n: SimpleNamespace(action=a) for n, a in zip(NAMES, actions, strict=True)}
            moves, frames, violation, _ = await f.advance(frames, cmd, numbers, event)
            if violation:
                report.update(result='safety', reason=violation)
                break
            event['moves'] = [m[1] for m in moves]
            if any(m['blocked'] for m in event['moves']):
                report.update(result='safety', reason='motion blocked')
                break
            for n, c, d in zip(NAMES, world.centres, dest, strict=True):
                if not np.allclose(frames[n].position, point(c, (d % 64) // 4)) or not np.isclose(
                    (frames[n].yaw_deg - 90 * (d % 4) + 180) % 360, 180
                ):
                    raise ValueError('Motion off graph')
            state = State(dest, (*state.log, dest))
            atomic(folder / 'flight.json', report)
    finally:
        atomic(folder / 'flight.json', report)
        await f.close()


def execute(base, multistep=False):
    protocol(base)
    root = base / 'focus'
    spec = read(root / 'protocol.json')
    manifest = read(root / 'frozen.json')
    if manifest['actor'] != digest(root / 'actor.pt') or manifest['protocol'] != digest(
        root / 'protocol.json'
    ):
        raise ValueError('Policy or configuration mismatch')
    actor = load_actor(root / 'actor.pt')
    world = World(base, spec, 'test', geometry_only=True)
    index = 0
    if multistep:
        index = next(i for i, r in enumerate(read(root / 'evaluation.json')['runs']) if r['ticks'] > 1)
    start = starts(spec['test_seed'], index + 1, world)[index]
    folder = root / ('live_multistep' if multistep else 'live')
    folder.mkdir(exist_ok=False)
    report = dict(start=start, actor=manifest['actor'], steps=[], result='incomplete')
    task, options, record = scene(spec, 'test')
    path = setup(folder, spec, task)
    detector = ApexInference()
    with (folder / 'simulator.log').open('a') as log, launch_episode(path, log, spec['scene']):
        f = WaypointFlight(
            task, options, detector, DirectionalGRPO(task, 0, 0.05), record['object_position'], 12.0
        )
        prepare(f, spec)
        asyncio.run(run(folder, f, world, actor, record['object_position'], report))
    print(report['result'], len(report['steps']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--multistep', action='store_true')
    args = parser.parse_args()
    execute(args.root, args.multistep)
