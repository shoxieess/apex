"""Generate observable semantic maps and keep evaluation outcomes in a separate file."""

import argparse
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from uav_search.apex_branch_map import ApexInference, SemanticMap
from uav_search.grpo_stage6 import read, scenario, write_json
from uav_search.grpo_stage8 import location
from uav_search.grpo_stage9 import local_spec, protocol
from uav_search.mediation_grpo import digest


class Cached:
    def __init__(self, detector, answer):
        self.semantics = detector.semantics
        self.answer = answer

    def describe(self, *_):
        return self.answer


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    write_json(tmp, value)
    tmp.replace(path)


def process(folder, row, plan, detector):
    task, _, record = scenario(local_spec(plan['spec'], row), 'train')
    frames = torch.load(folder / 'frames.pt', weights_only=False)
    base = frames.pop('base')
    frames['own'] = base[row['receiver']]
    selected = ['own', 'prior', 'sham', 'm0', 'm1', 'm2', 'm3']
    path = folder / 'descriptions.json'
    responses = read(path) if path.exists() else {}

    def query(k):
        for retry in range(3):
            desc = detector.describe(frames[k], task)
            if desc['success']:
                return k, desc
            time.sleep(2**retry)
        raise RuntimeError('Qwen unavailable ' + str(desc.get('error_kind')))

    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(query, k) for k in selected if k not in responses]
        if not (folder / 'labels.json').exists():
            labels = {
                k: location(
                    detector.locate({f.uav_id: f}, task.detector_labels[0]), record['object_position']
                )
                for k, f in frames.items()
            }
            atomic(folder / 'labels.json', labels)
        for f in futures:
            k, desc = f.result()
            responses[k] = desc
            atomic(path, responses)
    saved = {}
    for key in selected:
        mem = SemanticMap(task)
        frame = frames[key]
        n = frame.uav_id
        source = None if key == 'own' else key if key in ('prior', 'sham') else 'source'
        asyncio.run(mem.commit(Cached(detector, responses[key]), task, {n: frame}, {n: source}, 0.0))
        if key == 'own':
            saved['memory'] = mem
        else:
            saved[key] = mem.views[-1]
    saved['frames'] = base
    saved['frame_hash'] = digest(folder / 'frames.pt')
    torch.save(saved, folder / 'maps.tmp')
    (folder / 'maps.tmp').replace(folder / 'maps.pt')
    print('Maps ready', folder, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    plan = protocol(args.root)
    detector = ApexInference()
    for row in plan['layouts']:
        folder = args.root / row['id']
        if (folder / 'maps.pt').exists():
            continue
        start = time.monotonic()
        while args.wait and not (folder / 'frames.pt').exists() and time.monotonic() - start < 300:
            time.sleep(2)
        if (folder / 'frames.pt').exists():
            process(folder, row, plan, detector)
