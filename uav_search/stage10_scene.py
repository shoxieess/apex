"""Three disjoint search sectors sampled from calibrated AirSim RGB-D waypoints."""

import argparse
import asyncio
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.fleet_airsim import configure_scene
from uav_search.fleet_search import load_profile
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read, write_json
from uav_search.waypoint_branch import ViewBank, WaypointFlight

NAMES = 'ABC'
STEPS = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
REL = np.array([0, -1, 1, 2])


def protocol(root):
    root.mkdir(exist_ok=True, parents=True)
    path = root / 'protocol.json'
    settings = read(config.ROOT / 'configs/grpo_stage10.json')
    if not path.exists():
        write_json(path, settings)
    if read(path) != settings:
        raise ValueError('Experiment configuration changed')
    return settings


def scene(spec, split):
    task, options = load_profile(config.ROOT / spec['profile'], 3)
    record = next(
        v for v in read(config.ROOT / 'uav_search/task_map/val_tasks.json') if v['task_id'] == spec['task_id']
    )
    fleet = []
    for a, (x, y) in zip(task.aircraft, spec['sectors'][split], strict=True):
        fleet.append(
            replace(
                a,
                spawn_ned=(x, y, 0.0),
                initial_heading_deg=0,
                region_xy=(x - 7.51, y - 7.51, x + 7.51, y + 7.51),
            )
        )
    task = replace(
        task,
        aircraft=tuple(fleet),
        target_id=record['object_name'],
        description=record['description'],
        detector_labels=(record['object_name'],),
        task_id=str(spec['task_id']),
        map_origin_ned=tuple(spec['origin']),
        max_steps_per_uav=spec['ticks'],
        timeout_s=180,
    )
    task.validate_launch()
    return task, replace(options, camera_pitch_deg=spec['pitch'], step_m=spec['step_m']), record


def point(centre, node):
    return np.array([*(centre + (np.array(divmod(node, 4)) - 1.5) * 4), -12.0])


def neighbor(node, d):
    pos = np.array(divmod(node, 4)) + STEPS[d]
    return int(pos @ [4, 1]) if ((pos >= 0) & (pos < 4)).all() else -1


def setup(root, spec, task):
    port = spec['port']
    os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(port))
    settings = configure_scene(read(config.ROOT / 'settings.json'), task, port)
    for cap in settings['CameraDefaults']['CaptureSettings']:
        side = 512 if cap['ImageType'] == 0 else 256
        cap.update(Width=side, Height=side, FOV_Degrees=90)
    for a, pad in zip(task.aircraft, spec['pads'], strict=True):
        settings['Vehicles'][a.vehicle_name].update(X=pad[0], Y=pad[1])
    path = root / 'settings.json'
    write_json(path, dict(settings, LocalHostIp='127.0.0.1'))
    return path


def prepare(f, spec):
    for v, pad in zip(f.vehicles.values(), spec['pads'], strict=True):
        v.offset = np.array([*pad, 0.0])


async def scan(root, spec, f):
    try:
        await f.both('start')
        for n, v in f.vehicles.items():
            await f.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await f.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
            await f.platform.call(
                n, lambda v=v: v.client.moveByVelocityAsync(0.0, 0.0, 0.0, 2000, vehicle_name=v.name)
            )
        await f.pause(True)
        for split, centres in spec['sectors'].items():
            folder = root / split
            folder.mkdir(exist_ok=True)
            for i in range(64):
                path = folder / f'{i:02}.pt'
                if path.exists():
                    continue
                node, d = divmod(i, 4)
                poses = {n: (point(c, node), float(90 * d)) for n, c in zip(NAMES, centres, strict=True)}
                f.detector = ViewBank(None)
                frames, checks = await f.observe(i, poses, dict.fromkeys(NAMES, 0))
                torch.save(dict(frames=frames, checks=checks), path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)
                print(split, i, flush=True)
    finally:
        await f.close()


def capture(root):
    spec = protocol(root)
    task, options, record = scene(spec, 'train')
    scene(spec, 'test')
    path = setup(root, spec, task)
    with (root / 'simulator.log').open('a') as log, launch_episode(path, log, spec['scene']):
        f = WaypointFlight(
            task, options, None, DirectionalGRPO(task, 0, 0.05), record['object_position'], 12.0
        )
        prepare(f, spec)
        asyncio.run(scan(root, spec, f))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    capture(parser.parse_args().root)
