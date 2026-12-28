"""Paired histories for a two-step scout and two frozen camera agents on the AirSim waypoint graph."""

from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.grpo_stage6 import read
from uav_search.grpo_stage11 import load_model
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage11_task import Search


def seal(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f'Changed inputs at {path}')
    else:
        atomic(path, obj)


def protocol(root, rescue=False):
    root.mkdir(parents=True, exist_ok=True)
    spec = read(config.ROOT / ('configs/grpo_stage12_rescue.json' if rescue else 'configs/grpo_stage12.json'))
    seal(root / 'protocol.json', spec)
    return spec


class Mission:
    def __init__(self, root: Path, split, receiver=None, *, rescue=False):
        spec = self.spec = protocol(root, rescue)
        base = config.ROOT / spec['source']
        self.split = split
        fold = 'test' if split == 'test' else 'train'
        self.search = s = Search(base, fold)
        receiver = receiver or spec['receiver']
        path = base / str(receiver) / 'actor.pt'
        if digest(path) != read(base / 'frozen.json')[str(receiver)]:
            raise ValueError('Receiver changed')
        self.team = load_model(path).requires_grad_(False)
        self.n, seed = spec['splits'][split]
        rng = np.random.default_rng(seed)
        # Admissibility uses movement constraints only. Each first move has a distinct, non-return extension.
        graph = s.world.move
        options = {}
        for p in range(128, 192):
            eligible = [k for k, v in enumerate(graph[p]) if v >= 0 and np.any(graph[v, :3] >= 0)]
            if len(eligible) >= 2:
                options[p] = eligible
        starts = [[], []]
        for p, paths in s.routes.items():
            if len(paths) > 1:
                starts[p // 64].append(p)
        self.start = np.stack([rng.choice(pool, self.n) for pool in [*starts, list(options)]], 1)
        self.first = np.array([rng.choice(options[p], 2, replace=False) for p in self.start[:, 2]])
        self.next = np.array(
            [
                [rng.choice(np.flatnonzero(graph[graph[p, a], :3] >= 0)) for a in ab]
                for p, ab in zip(self.start[:, 2], self.first, strict=True)
            ]
        )
        # A station is a directional measurement on an incoming edge, so crossing paths may access
        # different channels. A second station can re-measure or serve the other recipient.
        self.follow = rng.integers(0, 2, (self.n, 2))
        self.prior = np.sort(rng.uniform(*spec['priors'], (self.n, 2)), 1)
        self.prior = np.stack([self.prior, self.prior[:, ::-1]], 1)
        self.q = rng.uniform(*spec['quality'], (self.n, 2, 2))
        self.link = rng.uniform(*spec['delivery'], (self.n, 2, 2))
        self.cost = spec['second_cost']
        self.cameras = self.start[:, :2]
        chart = torch.from_numpy(s.charts[self.cameras])
        mask = torch.from_numpy(s.mask[self.cameras])
        view = self.team.visibility(chart).squeeze(-1).sigmoid().masked_fill(~mask[..., None], 0)
        self.view = view.amax(-2).numpy().astype(float)
        data = {
            k: getattr(self, k).tolist()
            for k in ['start', 'first', 'next', 'follow', 'prior', 'q', 'link', 'view']
        }
        data.update(graph=digest(base / f'{fold}_layouts.json'), receiver=digest(path))
        seal(root / f'{split}-{receiver}.json', data)
        self.x = self.observed()

    def observed(self):
        # layout x history x first recipient x features; no signals, hidden assignments or future hits.
        rows = []
        for j in range(2):
            arr = [self.prior[:, :, j], self.prior[:, :, 1 - j]]
            for u in [j, 1 - j]:
                for x in [
                    self.q[:, u, 0],
                    self.link[:, u, 0],
                    self.q[:, u, 1],
                    self.link[:, u, 1],
                    self.follow[:, u] == u,
                    np.min(self.view[:, u], 1),
                    np.max(self.view[:, u], 1),
                ]:
                    arr.append(np.broadcast_to(x[:, None], (self.n, 2)))
            rows.append(np.stack(arr, -1))
        return np.stack(rows, 2).astype(np.float32)

    def question(self, i, h, j):
        def describe(k):
            v = self.view[i, k]
            return dict(
                existing_certainty=round(float(self.prior[i, h, k]), 3),
                estimated_camera_coverage=sorted(np.round(v, 3).tolist()),
                now=dict(
                    strength=round(float(self.q[i, k, 0]), 3),
                    delivery_probability=round(float(self.link[i, k, 0]), 3),
                ),
                optional_next=dict(
                    recipient='same' if self.follow[i, k] == k else 'other',
                    strength=round(float(self.q[i, k, 1]), 3),
                    delivery_probability=round(float(self.link[i, k, 1]), 3),
                ),
            )

        return dict(
            goal='Locate BOTH independently assigned emergency beacons. Each camera drone can fly only one route to one of two zones.',
            evidence='Certainty and measurement strength range from zero (uninformative) to one (reliable). Camera coverage estimates for two zones are imperfect. Repeated messages retain only the stronger measurement.',
            timing='Choose ONE first flight. Only its own optional next flight is reachable afterwards, at a cost of 0.045. The scout observes whether the first packet arrived before deciding to continue.',
            proposed_first_flight=describe(j),
            alternative_first_flight=describe(1 - j),
        )
