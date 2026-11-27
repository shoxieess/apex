"""An isolated PPO inference process for each UAV in a flight DAG."""

import asyncio
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing
import os

from uav_search.policy_runtime import Policy


_policy = None
_owner = None


def initialize_worker(owner):
    import torch

    global _policy, _owner
    torch.set_num_threads(1)
    _policy = Policy()
    _owner = owner


def identity():
    return dict(uav_id=_owner, pid=os.getpid())


def infer(owner, inputs):
    if owner != _owner:
        raise ValueError('PPO request reached the wrong UAV worker')
    attraction = inputs['attraction_map_input']
    return (_policy.probabilities(inputs),
            dict(identity(), target_input_sha256=sha256(attraction.tobytes()).hexdigest(),
                 target_input_voxels=int((attraction > 0).sum())))


class FleetPolicy:
    def __init__(self, uav_ids):
        context = multiprocessing.get_context('spawn')
        self.workers = {
            name: ProcessPoolExecutor(max_workers=1, mp_context=context,
                                      initializer=initialize_worker, initargs=(name,))
            for name in uav_ids
        }

    async def start(self):
        loop = asyncio.get_running_loop()
        workers = await asyncio.gather(*(loop.run_in_executor(pool, identity) for pool in self.workers.values()))
        if [worker['uav_id'] for worker in workers] != list(self.workers) or len({w['pid'] for w in workers}) != len(workers):
            raise RuntimeError('Every UAV needs its own PPO process')
        return workers

    async def probabilities(self, uav_id, inputs):
        return await asyncio.get_running_loop().run_in_executor(self.workers[uav_id], infer, uav_id, inputs)

    def close(self):
        for pool in self.workers.values():
            pool.shutdown(cancel_futures=True)
