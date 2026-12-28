"""Replay one or two locked Stage 12 plans in AirSim and score freshly detected camera endpoints."""

import argparse
import asyncio
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from uav_search import config
from uav_search.apex_branch_map import ApexInference
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read
from uav_search.grpo_stage8 import HandoffFlight
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage10_scene import NAMES, point, prepare, scene, setup
from uav_search.stage11_task import score_hit
from uav_search.stage12_task import Mission
from uav_search.waypoint_branch import ViewBank

SPEED = 1.4


def schedule(env, plan):
    """Validate the entire plan before launch, including the first move's allowed extension."""
    i = plan['layout']
    if not 0 <= i < env.n or plan['history'] not in (0, 1) or plan['start'] != env.start[i].tolist():
        raise ValueError('Test layout, history or start mismatch')
    first, extra = plan['actions']
    j = env.first[i].tolist().index(first)
    if extra is not None and extra != env.next[i, j]:
        raise ValueError('Second measurement is not reachable from this first action')
    a, b = plan['routes']
    for start, path in zip(plan['start'][:2], (a, b), strict=True):
        if tuple(path) not in [turns for _, turns in env.search.routes[start]]:
            raise ValueError('Camera route is not in the locked mission graph')
    if len(plan['targets']) != 2 or any(k not in (0, 1) for k in plan['targets']):
        raise ValueError('Invalid beacon assignments')
    # The idle second slot is a real hover. All five steps maintain the same exposure clock.
    actions = [[None, None, first], [None, None, extra]] + [[x, y, None] for x, y in zip(a, b, strict=True)]
    codes = plan['start'].copy()
    steps = []
    for tick, act in enumerate(actions):
        for k, turn in enumerate(act):
            if turn is not None:
                codes[k] = int(env.search.world.move[codes[k], turn])
                if codes[k] < 0:
                    raise ValueError('Illegal movement in flight plan')
        steps.append(dict(tick=tick, actions=act, expected=codes.copy()))
    return steps


def save_frames(folder, frames, checks, prefix):
    for n in NAMES:
        path = folder / f'{prefix}-{n}.png'
        path.write_bytes(frames[n].png)
        if checks[n]['reused'] or digest(path) != checks[n]['fresh_digest']:
            raise ValueError('Camera image failed freshness check')


async def replay(folder, flight, env, record):
    world = env.search.world
    poses = {
        n: (point(c, (v % 64) // 4), 90.0 * (v % 4))
        for n, c, v in zip(NAMES, world.centres, record['start'], strict=True)
    }
    flight.detector = ViewBank(flight.primary_bank.base)
    numbers = dict.fromkeys(NAMES, 0)
    await flight.write_poses(poses)
    await flight.hold_heading({n: pose[1] for n, pose in poses.items()}, 1.5)
    frames, record['initial'] = await flight.observe(0, poses, numbers)
    save_frames(folder, frames, record['initial'], 'start')
    for event in schedule(env, record):
        record['steps'].append(event)
        print('flight', record['index'], event['tick'], event['actions'], flush=True)
        cmd = {
            n: None if a is None else SimpleNamespace(action=a)
            for n, a in zip(NAMES, event['actions'], strict=True)
        }
        moves, frames, violation, _ = await flight.advance(frames, cmd, numbers, event)
        if violation:
            record.update(result='safety', reason=violation)
            return
        event['moves'] = [m[1] for m in moves]
        save_frames(folder, frames, event['sensors'], event['tick'])
        if any(m['blocked'] for m in event['moves']):
            record.update(result='safety', reason='motion blocked')
            return
        for n, c, d in zip(NAMES, world.centres, event['expected'], strict=True):
            if not np.allclose(frames[n].position, point(c, (d % 64) // 4)) or not np.isclose(
                (frames[n].yaw_deg - 90 * (d % 4) + 180) % 360, 180
            ):
                raise ValueError('Off graph')
        atomic(folder / 'flight.json', record)
    hits = [flight.detector.locate({n: frames[n]}, flight.task.detector_labels[0]) for n in 'AB']
    correct = [score_hit(h, k, env.search.spec) for h, k in zip(hits, record['targets'], strict=True)]
    record.update(hits=hits, correct=correct, result='success' if all(correct) else 'failure')


async def fly(folder, flight, env, records):
    try:
        await flight.both('start')
        for n, v in flight.vehicles.items():
            await flight.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await flight.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
            if abs(v.fov['0'] - 90) > 0.01:
                raise ValueError('Unexpected camera FOV')
        await flight.both('hover')
        await flight.pause(True)
        for record in records:
            dest = folder / str(record['index'])
            record['result'] = 'incomplete'
            try:
                await replay(dest, flight, env, record)
            except Exception as exc:
                record.update(result='error', reason=f'{type(exc).__name__}: {exc}')
                raise
            finally:
                atomic(dest / 'flight.json', record)
            print(record['index'], record['result'], record.get('reason', ''), flush=True)
            if record['result'] == 'safety':
                break
    finally:
        await flight.close()


def execute(root, rescue=False):
    env = Mission(root, 'test', rescue=rescue)
    plan_path = root / 'live_plan.json'
    plan = read(plan_path)
    if not 1 <= len(plan['runs']) <= 2 or not re.fullmatch('[0-9a-f]{64}', plan['actor']):
        raise ValueError('Expected an actor digest and one or two locked flights')
    for run in plan['runs']:
        schedule(env, run)
    spec = read(config.ROOT / env.search.spec['source'] / 'protocol.json')
    task, options, goal = scene(spec, 'test')
    folder = root / 'live'
    folder.mkdir(exist_ok=False)
    records = []
    for i, run in enumerate(plan['runs']):
        record = dict(
            run,
            index=i,
            plan_sha256=digest(plan_path),
            actor=plan['actor'],
            speed_mps=SPEED,
            steps=[],
            result='pending',
        )
        (folder / str(i)).mkdir()
        records.append(record)
    try:
        settings = setup(folder, spec, task)
        detector = ApexInference()
        with (folder / 'simulator.log').open('a') as log, launch_episode(settings, log, spec['scene']):
            flight = HandoffFlight(
                task, options, detector, DirectionalGRPO(task, 0, 0.05), goal['object_position'], 12.0
            )
            prepare(flight, spec)
            for v in flight.vehicles.values():
                v.translation_speed_mps = SPEED
            asyncio.run(fly(folder, flight, env, records))
    except Exception as exc:
        for record in records:
            if record['result'] == 'pending':
                record.update(result='skipped', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        for record in records:
            if record['result'] == 'pending':
                record.update(result='skipped', reason='Previous flight hit a safety check')
            atomic(folder / str(record['index']) / 'flight.json', record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--rescue', action='store_true')
    args = parser.parse_args()
    execute(args.root, args.rescue)
