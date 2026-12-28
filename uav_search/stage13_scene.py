"""AirSim four-berth rescue. Capture all scout options and a prior survey independently."""

import argparse
import asyncio
import hashlib
import math
import time
from dataclasses import replace
from pathlib import Path

import airsim
import numpy as np
import torch

from uav_search import config
from uav_search.apex_branch_map import project_best
from uav_search.fleet_search import Inference
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read
from uav_search.grpo_stage8 import HandoffFlight
from uav_search.stage9_perception import atomic
from uav_search.stage10_scene import NAMES, prepare, scene, setup
from uav_search.to_map_numpy import depth_image_to_world_points
from uav_search.train_fleet import TURNS
from uav_search.waypoint_branch import ViewBank

# Each boat has a public code. No one receives the identity of the distressed boat.
AXES = ('row', 'column', 'parity')
CODES = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))


def direction(yaw):
    return np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])


def layouts(spec):
    rng = np.random.default_rng(spec['scene_seed'])
    result = {}
    for split in ['train', 'test']:
        for i in range(spec[split]):
            shifts = (
                rng.uniform(-4, 4, (3, 2))
                if split == 'train'
                else rng.choice([-1, 1], (3, 2)) * rng.uniform(5, 9, (3, 2))
            )
            seats = (np.array(spec['centres']) + shifts).round(3)
            radius = rng.uniform(16, 20, 4) if split == 'train' else rng.uniform(20, 22, 4)
            boats = [
                dict(
                    pos=[*(seats[0] + d * direction(45 + t)).tolist(), 1.83],
                    yaw=round(float(45 + t + rng.uniform(35, 145)), 3),
                    asset='SM_Boat_01' if (i + j) % 2 else 'SM_Boat_02',
                    scale=1.15,
                )
                for j, (d, t) in enumerate(zip(radius, TURNS, strict=True))
            ]
            slots = {}
            for j, n in enumerate('BC', 1):
                slots[n] = []
                for t in TURNS[:3]:
                    d = float(rng.uniform(13, 16))
                    delta = float(rng.uniform(2.4, 3.5))
                    slots[n].append(
                        [
                            (seats[j] + d * direction(t) + s * delta * direction(t + 90)).round(4).tolist()
                            for s in (-1, 1)
                        ]
                    )
            result[f'{split}{i:02}'] = dict(
                split=split,
                seats=seats.tolist(),
                boats=boats,
                slots=slots,
                axes={n: rng.permutation(3).tolist() for n in 'BC'},
            )
    return result


def registry(root):
    root.mkdir(exist_ok=True, parents=True)
    spec = read(config.ROOT / 'configs/grpo_stage13_scene.json')
    table = layouts(spec)
    if (root / 'response.json').exists():
        phase = read(root / 'response.json')
        spec.update(test=phase['survey_holdout'], holdout_seed=phase['survey_seed'], port=44934)
        fresh = layouts(dict(spec, scene_seed=phase['survey_seed']))
        table = {k: v for k, v in table.items() if v['split'] == 'train'}
        table.update({k: v for k, v in fresh.items() if v['split'] == 'test'})
    path = root / 'geometry.json'
    manifest = dict(spec=spec, layouts=table)
    if not path.exists():
        atomic(path, manifest)
    if read(path) != manifest:
        raise ValueError('Geometry changed')
    return spec, table


def station(spec, layout):
    t, opt, _ = scene(dict(spec, sectors={'survey': layout['seats']}), 'survey')
    return replace(
        t,
        task_id='rescue-13',
        description='Locate the distressed vessel at one of four berths.',
        target_id='Boat',
        detector_labels=('Boat',),
    ), opt


def position(layout, n, i, dist):
    yaw = (45 if n == 'A' else 0) + TURNS[i]
    return np.array([*(layout['seats'][NAMES.index(n)] + dist * direction(yaw)), -12.0]), yaw


def traffic(layout, target):
    for i, b in enumerate(layout['boats']):
        yield f'Vessel{i}', b['asset'], b['pos'], b['yaw'], (b['scale'],) * 3
    for n in 'BC':
        for j, axis in enumerate(layout['axes'][n]):
            xy = layout['slots'][n][j][CODES[target][axis]]
            yield f'Pole{n}{j}', 'Cylinder', [*xy, 0.75], 0, (0.7, 0.7, 4.0)
            yield f'Head{n}{j}', 'Sphere', [*xy, -1.35], 0, (2.0, 2.0, 2.0)


class Harbour:
    def __init__(self, f):
        self.f = f
        self.objects = {}
        self.version = 0

    async def place(self, layout, target):
        v = self.f.vehicles['A']

        async def rpc(method, *args):
            return await self.f.platform.call('A', getattr(v.client, method), *args)

        self.version += 1
        for tag, mesh, xyz, yaw, scale in traffic(layout, target):
            pose = airsim.Pose(airsim.Vector3r(*xyz), airsim.to_quaternion(0, 0, math.radians(yaw)))
            identity = (mesh, xyz, yaw, scale)
            if tag in self.objects and self.objects[tag][0] != identity:
                if not await rpc('simDestroyObject', self.objects.pop(tag)[1]):
                    raise ValueError('Object removal failed')
            if tag not in self.objects:
                name = await rpc(
                    'simSpawnObject',
                    f'SAR13_{self.version}_{tag}',
                    mesh,
                    pose,
                    airsim.Vector3r(*scale),
                    False,
                )
                self.objects[tag] = identity, name
            else:
                name = self.objects[tag][1]
            back = await rpc('simGetObjectPose', name)
            if not np.allclose(back.position.to_numpy_array(), xyz, atol=0.025, rtol=0):
                raise ValueError(f'Object {name} did not settle: {back.position} vs {xyz}')


def read_mast(frame, slots, spec):
    view = frame.target
    points = depth_image_to_world_points(view.depth, view.fov, view.position, view.orientation)
    points = points[(points[:, 2] < -0.4) & (points[:, 2] > -2.7), :2]
    counts = [int((np.linalg.norm(points - xy, axis=-1) < 1.2).sum()) for xy in slots]
    usable = max(counts) >= spec['min_points'] and max(counts) > spec['min_ratio'] * min(counts)
    return dict(counts=counts, bit=int(np.argmax(counts)) if usable else None)


class BoatFinder(Inference):
    def __init__(self):
        Inference.__init__(self, 'cuda', 'cuda')
        self.target_models = self.dino('cuda')

    @torch.no_grad()
    def locate(self, frames, label):
        # Single-word detector. Keep box threshold, use the same text threshold
        # after calibration on the FIRST FOUR train00 exposures only.
        proc, model = self.target_models
        frame = frames['A']
        inputs = proc(images=frame.rgb, text=[[label]], return_tensors='pt').to('cuda')
        out = model(**inputs)
        result = proc.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=0.30, text_threshold=0.30, target_sizes=[frame.rgb.size[::-1]]
        )[0]
        return project_best(result, frame, label)


def localize(detector, frame, layout, spec):
    hit = detector.locate({'A': frame}, 'Boat')
    errors = [math.dist(hit['point_ned'], b['pos']) if hit else None for b in layout['boats']]
    return dict(
        hit=hit, errors=errors, success=[e is not None and e < spec['detector_radius_m'] for e in errors]
    )


def create(task, options, spec, detector=None):
    f = HandoffFlight(task, options, detector, DirectionalGRPO(task, 0, 0.05), [0.0, 0.0, 0.0], 12.0)
    prepare(f, spec)
    return f


async def init(f):
    await f.both('start')
    for n, v in f.vehicles.items():
        await f.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
        v.fov['0'] = await f.platform.call(
            n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
        )
        if abs(v.fov['0'] - 90) > 0.01:
            raise ValueError('FOV != 90')
        await f.platform.call(
            n, lambda v=v: v.client.moveByVelocityAsync(0.0, 0.0, 0.0, 3600, vehicle_name=v.name)
        )
    await f.pause(True)
    return Harbour(f)


async def capture(f, root, spec, items):
    try:
        harbour = await init(f)
        for key, layout in items:
            for target in range(4):
                folder = root / key / str(target)
                folder.mkdir(exist_ok=True, parents=True)
                if all((folder / f'{j}.pt').exists() for j in range(6)):
                    continue
                await harbour.place(layout, target)
                for j in range(6):
                    path = folder / f'{j}.pt'
                    if path.exists():
                        continue
                    poses = {
                        n: position(layout, n, j % 4 if n == 'A' else j % 3, 4 if j < 3 or n == 'A' else 1.0)
                        for n in NAMES
                    }
                    f.detector = ViewBank(None)
                    frames, checks = await f.observe(j, poses, dict.fromkeys(NAMES, 0))
                    torch.save(
                        dict(frames=frames, checks=checks, key=key, target=target, index=j),
                        path.with_suffix('.tmp'),
                    )
                    path.with_suffix('.tmp').replace(path)
                    for n in NAMES:
                        (folder / f'{j}-{n}.png').write_bytes(frames[n].png)
                    print(
                        key,
                        target,
                        j,
                        *(read_mast(frames[n], layout['slots'][n][j % 3], spec) for n in 'BC'),
                        flush=True,
                    )
    finally:
        await f.close()


def parse(folder, layout, spec, detector):
    out = dict(terminal=[], B=[], C=[], checks=[])
    for j in range(6):
        data = torch.load(folder / f'{j}.pt', weights_only=False)
        if (data['key'], data['target'], data['index']) != (folder.parent.name, int(folder.name), j):
            raise ValueError('Misindexed exposure')
        for n, frame in data['frames'].items():
            chk = data['checks'][n]
            if chk['reused'] or chk['fresh_digest'] != hashlib.sha256(frame.png).hexdigest():
                raise ValueError('Stale view')
            if n != 'A':
                out[n].append(read_mast(frame, layout['slots'][n][j % 3], spec))
            elif j < 4:
                out['terminal'].append(localize(detector, frame, layout, spec))
        out['checks'].append(data['checks'])
    atomic(folder / 'views.json', out)
    print(folder, [v['success'] for v in out['terminal']], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--parse', action='store_true')
    p.add_argument('--wait', action='store_true')
    p.add_argument('--only', nargs='+')
    args = p.parse_args()
    spec, table = registry(args.root)
    items = [(k, v) for k, v in table.items() if not args.only or k in args.only]
    if (args.root / 'response.json').exists():
        items = [(k, v) for k, v in items if v['split'] == 'test']
    root = args.root / 'views'
    if args.parse:
        detector = BoatFinder()
        for key, layout in items:
            for target in range(4):
                folder = root / key / str(target)
                deadline = time.monotonic() + 240
                while args.wait and not (folder / '5.pt').exists() and time.monotonic() < deadline:
                    time.sleep(2)
                if not (folder / 'views.json').exists():
                    parse(folder, layout, spec, detector)
    else:
        task, opt = station(spec, items[0][1])
        path = setup(args.root, spec, task)
        with (args.root / 'simulator.log').open('a') as log, launch_episode(path, log, spec['scene']):
            asyncio.run(capture(create(task, opt, spec), root, spec, items))


if __name__ == '__main__':
    main()
