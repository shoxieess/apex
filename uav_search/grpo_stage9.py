"""Stage 9. Acquire independent AirSim waypoint exposures for a complete crossed design."""

import argparse
import asyncio
import os
from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.fleet_airsim import configure_scene
from uav_search.fleet_search import endpoint_at
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read, scenario, write_json
from uav_search.mediation_grpo import digest
from uav_search.train_fleet import TURNS
from uav_search.waypoint_branch import ViewBank, WaypointFlight


def layouts(settings):
    rng = np.random.default_rng(settings['seed'])
    rows = []
    for i in range(settings['layouts']):
        r = 'AB'[(i // 4 + i % 2) % 2]
        s = 'B' if r == 'A' else 'A'
        # Cycle the approach quadrant for each receiver, separately randomize heading.
        az = 90 * (i % 4)
        other = az + (90 if i // 8 == 0 else -90 if i // 8 == 1 else 180)
        seats = {}
        for n, yaw in [(s, other), (r, az)]:
            rad = np.radians(yaw)
            distance = rng.uniform(16, 21) if n == s else rng.uniform(14, 19)
            centre = np.array([-72.0, 150.8])
            pos = centre - distance * np.array([np.cos(rad), np.sin(rad)]) + rng.uniform(-1, 1, 2)
            seats[n] = [*pos.tolist(), float(rng.integers(4) * 90 + rng.uniform(-9, 9))]
        rows.append(
            dict(
                id=f'pair-{i:02}',
                sender=s,
                receiver=r,
                quadrant=az,
                seats=[seats[k] for k in 'AB'],
                prior_yaw=float(other + rng.uniform(-12, 12)),
                order=rng.permutation(4).tolist(),
                replies=rng.permutation(4).tolist(),
            )
        )
    return rows


def local_spec(spec, row):
    regions = [[x - 6, y - 6, x + 6, y + 6] for x, y, _ in row['seats']]
    return dict(spec, train=row['seats'], region_xy=regions)


def protocol(root):
    settings = read(config.ROOT / 'configs/grpo_stage9.json')
    spec = read(config.ROOT / 'configs/grpo_stage8.json')
    entries = layouts(settings)
    for row in entries:
        scenario(local_spec(spec, row), 'train')
    data = dict(
        settings=settings,
        spec=spec,
        layouts=entries,
        frozen=digest(config.ROOT / settings['previous'] / 'frozen.json'),
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'protocol.json'
    if not path.exists():
        write_json(path, data)
    if read(path) != data:
        raise ValueError('Use a new directory for a changed design')
    return data


def poses(row, name, altitude, step):
    poses = {n: (np.array([x, y, altitude]), yaw) for n, (x, y, yaw) in zip('AB', row['seats'], strict=True)}
    s, r = row['sender'], row['receiver']
    if name in ('prior', 'sham'):
        poses[s] = (poses[s][0], row['prior_yaw'] + (180 if name == 'sham' else 0))
    elif name != 'base':
        n = s if name.startswith('m') else r
        point, yaw = poses[n]
        yaw += TURNS[int(name[-1])]
        poses[n] = (endpoint_at(point, yaw, step, altitude), yaw)
    return poses


async def capture(flight, root, rows):
    try:
        await flight.both('start')
        for n, v in flight.vehicles.items():
            await flight.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await flight.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
            # Clear the take-off position controller while rendering discrete endpoints.
            await flight.platform.call(
                n, lambda v=v: v.client.moveByVelocityAsync(0.0, 0.0, 0.0, 2000, vehicle_name=v.name)
            )
        await flight.pause(True)
        for row in rows:
            folder = root / row['id']
            folder.mkdir(exist_ok=True)
            if (folder / 'frames.pt').exists():
                continue
            names = [
                'prior',
                'sham',
                'base',
                *[f'm{a}' for a in row['order']],
                *[f'y{a}' for a in row['replies']],
                *[f'z{a}' for a in reversed(row['replies'])],
            ]
            check, frames = {}, {}
            for i, name in enumerate(names):
                flight.detector = ViewBank(None)
                p = poses(row, name, flight.task.cruise_z, flight.options.step_m)
                images, check[name] = await flight.observe(i, p, dict.fromkeys('AB', 0))
                who = row['receiver'] if name[0] in 'yz' else row['sender']
                frames[name] = images if name == 'base' else images[who]
            write_json(folder / 'camera.json', check)
            torch.save(frames, folder / 'frames.tmp')
            (folder / 'frames.tmp').replace(folder / 'frames.pt')
            print('Captured', folder, flush=True)
    finally:
        await flight.close()


def collect(root, plan):
    spec = plan['spec']
    task, opts, record = scenario(spec, 'train')
    port = plan['settings']['port']
    os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(port))
    settings = configure_scene(read(config.ROOT / 'settings.json'), task, port)
    for c in settings['CameraDefaults']['CaptureSettings']:
        side = 512 if c['ImageType'] == 0 else 256
        c.update(Width=side, Height=side, FOV_Degrees=90)
    path = root / 'settings.json'
    write_json(path, dict(settings, LocalHostIp='127.0.0.1'))
    with (root / 'simulator.log').open('a') as log, launch_episode(path, log, record['map']):
        flight = WaypointFlight(
            task, opts, None, DirectionalGRPO(task, 0, 0.05), record['object_position'], spec['step_seconds']
        )
        asyncio.run(capture(flight, root, plan['layouts']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    collect(args.root, protocol(args.root))
