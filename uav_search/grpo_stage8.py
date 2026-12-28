"""AirSim source-action/semantic-message/receiver-action experiment at a fixed handoff state."""

import argparse
import asyncio
import copy
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from uav_search import config
from uav_search.action_branch import Fork, fingerprint
from uav_search.apex_branch_map import ApexInference
from uav_search.fleet_airsim import configure_scene
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import launch_episode, read, scenario, write_json
from uav_search.train_fleet import TURNS
from uav_search.waypoint_branch import ViewBank, WaypointFlight


def layouts(spec):
    rng = np.random.default_rng(spec['layout_seed'])
    rows = []
    for phase in ['train', 'test']:
        count = spec[phase + '_count']
        for i in range(count):
            sender = 'AB'[i % 2]
            # Counterbalance left/right provider moves and all four recipient headings.
            sign = 1 if (i // 2) % 2 else -1
            angle = [0, 90, 180, -90][(i // 4 + i // 2 + i % 2) % 4]
            seats = []
            for n, (x, y, _), axis in zip('AB', spec['train'], [0, -90], strict=True):
                yaw = axis + (90 * sign if n == sender else angle)
                seats.append([x + float(rng.uniform(-1, 1)), y + float(rng.uniform(-1, 1)), yaw])
            source = {'inward': 1 if sign == 1 else 2, 'outward': 2 if sign == 1 else 1}
            rows.append(
                {
                    'id': f'{phase}-{i:02}',
                    'phase': phase,
                    'sender': sender,
                    'receiver': 'B' if sender == 'A' else 'A',
                    'seats': seats,
                    'seed': int(rng.integers(1000, 1000000)),
                    'source': source,
                    'order': rng.permutation(list(source)).tolist(),
                    'moves': rng.permutation(4).tolist(),
                }
            )
    return rows


def location(hit, reference):
    error = math.dist(hit['point_ned'], reference) if hit else None
    return {'hit': hit, 'error_m': error, 'success': error is not None and error < 10}


class HandoffFlight(WaypointFlight):
    async def execute_move(self, n, start, d, numbers):
        if d is None:
            await self.platform.call(n, self.vehicles[n].hover)
            return (start.position, start.yaw_deg), {'blocked': None, 'moved_m': 0.0}
        return await super().execute_move(n, start, d, numbers)

    async def move(self, fork, n, action, tick):
        if not fork.decisions[n].mask[action]:
            raise ValueError('Illegal experimental move')
        self.detector = ViewBank(self.primary_bank.base)
        err = await self.restore(fork)
        ds = {name: None for name in self.names}
        ds[n] = SimpleNamespace(action=action)
        event = {'tick': tick, 'uav': n, 'action': action, 'turn': TURNS[action], 'restore_error': err}
        results, frames, violation, _ = await self.advance(fork.frames, ds, dict(fork.numbers), event)
        if violation:
            raise RuntimeError(violation)
        f = frames[n]
        status = results[self.names.index(n)][1]
        hit = self.detector.locate({n: f}, self.task.detector_labels[0])
        event.update(
            location(hit, self.reference),
            xyz=f.position.tolist(),
            yaw=f.yaw_deg,
            blocked=status['blocked'],
            moved_m=status['moved_m'],
        )
        if status['blocked']:
            event['success'] = False
        return event, f

    async def obtain(self, layout, spec, folder):
        s, r = layout['sender'], layout['receiver']
        self.sample_seed = layout['seed']
        self.greedy = True
        self.ep_id = layout['id']
        try:
            frames, numbers, memory = await self.start(layout['seed'])
            state, ds, _, _ = self.decide(frames, memory, 0, 0)
            if not all(d.mask.all() for d in ds.values()):
                raise ValueError('Layout must allow all four actions')
            fork = Fork(await self.kinematics(), frames, numbers, memory, 0.0, 0, state, ds)
            data = {
                'layout': layout,
                'initial': self.initial,
                'origin': fingerprint(state),
                'initial_hits': {
                    n: location(self.detector.locate({n: f}, 'Boat'), self.reference)
                    for n, f in frames.items()
                },
                'sources': {},
                'outcomes': [],
            }
            saved = {'fork': fork, 'sources': {}, 'responses': []}
            for label in layout['order']:
                action = layout['source'][label]
                event, f = await self.move(fork, s, action, 0)
                work = copy.deepcopy(memory)
                event['commit'] = (
                    await work.commit(self.detector, self.task, {s: f}, {s: 'source'}, self.seconds)
                )[0]
                # Deliver just this semantic observation. The receiver never sees
                # source motion, source depth, its result or the intervention label.
                msg = work.views[-1]
                saved['sources'][label] = {'view': msg, 'frame': f}
                data['sources'][label] = event
                print(folder, label, event['commit']['labels'], event['commit']['voxels'], flush=True)
            if layout['phase'] == 'test':
                from uav_search.mediation_grpo import live_decisions

                data['plan'] = live_decisions(folder.parent, spec, layout, self, fork, saved['sources'])
                write_json(folder / 'plan.json', data['plan'])
                data['live'] = {}
                saved['live'] = {}
                for arm in data['plan']['order']:
                    a = data['plan']['choices'][arm]['action']
                    event, f = await self.move(fork, r, a, 1)
                    data['live'][arm] = event
                    saved['live'][arm] = f
                    print(folder, 'live', arm, a, event['success'], flush=True)
            for rep in range(2 if spec['repeat_test'] and layout['phase'] == 'test' else 1):
                arm = {}
                images = {}
                order = layout['moves'] if rep == 0 else list(reversed(layout['moves']))
                for a in order:
                    event, f = await self.move(fork, r, a, 1)
                    arm[str(a)] = event
                    images[a] = f
                data['outcomes'].append(arm)
                saved['responses'].append(images)
                print(folder, rep, [int(arm[str(k)]['success']) for k in range(4)], flush=True)
            return data, saved
        finally:
            await self.close()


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
        for cap in settings['CameraDefaults']['CaptureSettings']:
            side = 512 if cap['ImageType'] == 0 else 256
            cap.update(Width=side, Height=side, FOV_Degrees=90)
        write_json(path, dict(settings, LocalHostIp='127.0.0.1'))
        try:
            with (folder / 'simulator.log').open('a') as log, launch_episode(path, log, record['map']):
                flight = HandoffFlight(
                    task, options, detector, actor, record['object_position'], spec['step_seconds']
                )
                data, saved = asyncio.run(flight.obtain(layout, spec, folder))
            torch.save(saved, folder / 'views.pt')
            write_json(folder / 'flight.tmp', dict(data, retries=attempt))
            (folder / 'flight.tmp').replace(folder / 'flight.json')
            break
        except Exception as exc:
            print('Interrupted', folder, type(exc).__name__, str(exc)[:170], flush=True)
            if attempt == 3 or isinstance(exc, (ValueError, TypeError, KeyError, AttributeError)):
                raise


def protocol(root):
    spec = read(config.ROOT / 'configs/grpo_stage8.json')
    root.mkdir(exist_ok=True, parents=True)
    manifest = {'spec': spec, 'layouts': layouts(spec)}
    path = root / 'protocol.json'
    if path.exists():
        if read(path) != manifest:
            raise ValueError('Incompatible protocol')
    else:
        write_json(path, manifest)
    return spec, manifest['layouts']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--phase', choices=('train', 'test'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec, rows = protocol(args.root)
    if args.phase == 'test' and not (args.root / 'frozen.json').exists():
        raise ValueError('Freeze the five policies before evaluation')
    detector = ApexInference()
    for row in rows:
        if row['phase'] == args.phase and not (args.root / row['id'] / 'flight.json').exists():
            collect(args.root, spec, row, detector)
