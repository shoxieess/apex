"""Preprocess each AirSim waypoint exactly once. Separate map inputs and hidden terminal labels."""

import argparse
import asyncio
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from uav_search.apex_branch_map import ApexInference, SemanticMap
from uav_search.fleet_airsim import corridor_blocker
from uav_search.fleet_memory import CELL_M
from uav_search.grpo_stage6 import read
from uav_search.grpo_stage8 import location
from uav_search.stage9_perception import Cached, atomic
from uav_search.stage10_scene import NAMES, STEPS, neighbor, protocol, scene


def clusters(view, origin):
    _, _, _, layer, ids, labels = view
    cells = np.argwhere(ids >= 0)
    keys = ids[tuple(cells.T)]
    points = np.array(origin) + (cells + 0.5) * CELL_M
    weights = layer[tuple(cells.T)][:, 0]
    results = []
    for k in np.unique(keys):
        p = points[keys == k]
        results.append(
            dict(
                label=labels[k].lower(),
                xy=p[:, :2].mean(0).tolist(),
                count=len(p),
                spread=float(np.linalg.norm(p[:, :2].std(0))),
                score=float(weights[keys == k].max()),
            )
        )
    return results


def query(detector, task, frame, path):
    if path.exists():
        return read(path)
    for i in range(4):
        response = detector.describe(frame, task)
        if response['success']:
            atomic(path, response)
            return response
        time.sleep(1 + i)
    raise RuntimeError(f'Failed to map {path}: {response.get("error_kind")}')


def process(root, spec, detector, split, wait):
    task, options, record = scene(spec, split)
    folder = root / split
    folder.mkdir(exist_ok=True)

    def jobs(pool):
        for i in range(64):
            path = folder / f'{i:02}.pt'
            deadline = time.monotonic() + 240
            while not path.exists() and wait and time.monotonic() < deadline:
                time.sleep(1)
            if not path.exists():
                raise FileNotFoundError(path)
            out = path.with_suffix('.json')
            if out.exists():
                continue
            data = torch.load(path, weights_only=False)
            requests = {
                n: pool.submit(query, detector, task, f, folder / f'{i:02}-{n}.json')
                for n, f in data['frames'].items()
            }
            yield i, out, data, requests

    with ThreadPoolExecutor(5) as pool:
        it = jobs(pool)
        job = next(it, None)
        while job:
            i, path, data, requests = job
            job = next(it, None)
            measurements = {}
            for name in NAMES:
                frame = data['frames'][name]
                chk = data['checks'][name]
                if chk['reused'] or chk['fresh_digest'] != hashlib.sha256(frame.png).hexdigest():
                    raise ValueError('Camera capture mismatch')
                m = SemanticMap(task)
                desc = requests[name].result()
                asyncio.run(m.commit(Cached(detector, desc), task, {name: frame}, {name: str(i)}, 0.0))
                node, d = divmod(i, 4)
                endpoint = frame.position + np.r_[STEPS[d] * options.step_m, 0]
                blocked = (
                    'boundary'
                    if neighbor(node, d) < 0
                    else corridor_blocker(frame.forward, frame.position, endpoint)
                )
                hit = detector.locate({name: frame}, task.detector_labels[0])
                measurements[name] = dict(
                    xyz=frame.position.tolist(),
                    yaw=frame.yaw_deg,
                    message=clusters(m.views[0], spec['origin']),
                    blocked=blocked,
                    check=chk,
                    terminal=location(hit, record['object_position']),
                )
                (folder / f'{i:02}-{name}.png').write_bytes(frame.png)
            atomic(path, measurements)
            print(
                split,
                i,
                [(k, bool(v['terminal']['hit']), v['terminal']['success']) for k, v in measurements.items()],
                flush=True,
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    spec = protocol(args.root)
    detector = ApexInference()
    for split in spec['sectors']:
        process(args.root, spec, detector, split, args.wait)
