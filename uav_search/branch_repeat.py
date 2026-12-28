"""Reverse-order replication for every saved intervention, without resampling the teacher."""

import argparse
import asyncio
import os
from pathlib import Path

import torch

from uav_search.action_branch import Flight, fingerprint
from uav_search.apex_branch_map import ApexInference
from uav_search.grpo_stage6 import (
    initial_actor,
    launch_episode,
    outcome,
    read,
    scenario,
    write_json,
)


async def repeat(flight, folder, dest):
    meta = read(folder / 'metrics.json')
    trial = meta['trial']
    fork = torch.load(folder / 'fork.pt', weights_only=False)
    flight.greedy = False
    flight.sample_seed = meta['sample_seed']
    flight.ep_id = folder.name
    try:
        await flight.both('start')
        for n, v in flight.vehicles.items():
            await flight.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await flight.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
        await flight.both('hover')
        await flight.pause(True)
        results = {}
        for name in ('changed', 'replay') if flight.sample_seed % 2 else ('replay', 'changed'):
            change = (trial['uav'], trial['alternative']) if name == 'changed' else None
            ep = await flight.fly(None, fork, change)
            if ep.timeline[0]['input_hash'] != fingerprint(fork.state):
                raise ValueError('Fork state mismatch')
            results[name] = {'metrics': ep.result, 'timeline': ep.timeline}
            print(dest, name, outcome(ep.result), ep.result['ticks'], flush=True)
            if ep.result['safety_violation']:
                break
        return results
    finally:
        await flight.close()


def run(root):
    spec = read(root / 'manifest.json')['spec']
    detector = ApexInference()
    task, options, record = scenario(spec, 'train')
    for folder in sorted(p.parent for p in root.glob('*/group-*/g*/fork.json')):
        meta = read(folder / 'metrics.json')
        if not meta['trial'] or meta['trial'].get('reason') == 'collision':
            continue
        dest = folder / 'repeat'
        if (dest / 'result.json').exists():
            continue
        dest.mkdir(exist_ok=True)
        seed = int(folder.parents[1].name)
        v = int(folder.parent.name.split('-')[1])
        actor = initial_actor(spec, seed)
        if v:
            actor.load_state_dict(
                torch.load(folder.parents[1] / f'group-{v - 1}' / 'checkpoint.pt', weights_only=True)['actor']
            )
        settings = read(folder / 'simulator_settings.json')
        for attempt in range(3):
            port = 44236 + attempt
            os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(port))
            path = dest / 'settings.json'
            write_json(path, dict(settings, ApiServerPort=port))
            try:
                with (dest / 'simulator.log').open('a') as log, launch_episode(path, log, record['map']):
                    flight = Flight(task, options, detector, actor, record['object_position'])
                    result = asyncio.run(repeat(flight, folder, dest))
                write_json(dest / 'result.tmp', dict(result, retries=attempt))
                (dest / 'result.tmp').replace(dest / 'result.json')
                break
            except Exception as error:
                print('Retry', folder, attempt, type(error).__name__, str(error)[:120], flush=True)
                if attempt == 2 or isinstance(error, ValueError):
                    raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    run(parser.parse_args().root)
