"""Lock the first nominated demand-switch pair, without checking endpoint labels or success."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage12 import load_scout
from uav_search.mediation_grpo import digest
from uav_search.stage12_credit import Responses
from uav_search.stage12_mining import rank, select
from uav_search.stage12_rescue import rank_rescue
from uav_search.stage12_task import Mission, seal


@torch.no_grad()
def plan(root, rescue=False):
    env = Mission(root, 'test', rescue=rescue)
    seed = env.spec['seeds'][0]
    path = root / str(seed) / 'fusion' / 'actor.pt'
    if digest(path) != read(root / 'frozen.json')[f'{seed}/fusion']:
        raise ValueError('Actor mismatch')
    actor = load_scout(path)
    p, c = actor(torch.from_numpy(env.x))
    choices = p.argmax(-1).numpy()
    ranks, _ = rank_rescue(root, env) if rescue else rank(root, env)
    candidates = select(env, ranks, 'fusion', seed)
    if rescue:
        i, fixed = min(
            (int(v), h)
            for v in candidates
            for h in range(2)
            if c[v, h, choices[v, h], 0] > 0.5 and c[v, h, choices[v, h], 1] <= 0.5
        )
    else:
        i = min(int(v) for v in candidates if choices[v, 0] != choices[v, 1])
    targets = np.array([0, 1])
    # Draw one shared set of random numbers and keep them fixed under the prior intervention.
    u = np.random.default_rng(12609).random(6)
    responses = Responses(env)
    runs = []
    for intervention in range(2):
        h = fixed if rescue else intervention
        a = int(choices[i, h])
        ack = intervention if rescue else int(u[2] < env.link[i, a, 0])
        more = bool(c[i, h, a, ack] > 0.5)
        delivered = [ack, int(more and u[3] < env.link[i, a, 1])]
        actions = [int(env.first[i, a]), int(env.next[i, a]) if more else None]
        packet = np.zeros(2)
        for k, receiver in enumerate((a, env.follow[i, a])):
            power = env.q[i, a, k]
            if delivered[k] and power > abs(packet[receiver]):
                packet[receiver] = (
                    power * (1 - 2 * targets[receiver]) * (1 if u[4 + k] < (1 + power) / 2 else -1)
                )
        prior = env.prior[i, h]
        private = prior * (1 - 2 * targets) * np.where(u[:2] < (1 + prior) / 2, 1, -1)
        poses = torch.tensor(env.cameras[i])
        route = responses.probs(poses, torch.tensor(private), torch.tensor(packet)).argmax(-1)
        routes = [list(env.search.routes[int(v)][int(r)][1]) for v, r in zip(poses, route, strict=True)]
        runs.append(
            dict(
                layout=i,
                history=h,
                start=env.start[i].tolist(),
                actions=actions,
                routes=routes,
                targets=targets.tolist(),
                first_recipient=a,
                delivered=delivered,
                private=private.tolist(),
                packet=packet.tolist(),
                scan_probs=p[i, h].tolist(),
                fly_probability=c[i, h, a, ack].item(),
            )
        )
    seal(root / 'live_plan.json', dict(actor=digest(path), runs=runs))
    print(runs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(1)
    parser.add_argument('--rescue', action='store_true')
    args = parser.parse_args()
    plan(args.root, args.rescue)
