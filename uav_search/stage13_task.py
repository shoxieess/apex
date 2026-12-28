"""Discrete three-stage search with measured RGB-D observations and simulated links.

Tables are a simulator. Only link forecasts, occupancy receipts and private symbol
values cross the decentralized policy boundary. In particular, the route network
does not get the berth codebook or the DINO table.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from uav_search import config
from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_scene import CODES, registry

WAIT = 3
EMPTY = 3  # also the column for no received measurement
POWERS = np.array([1, 3, 9])
OCCUPIED = (np.arange(8)[:, None] >> np.arange(3)) & 1
# Zero is missing, 1 is bit zero, 2 is bit one.
WORDS = (np.arange(27)[:, None] // POWERS) % 3
STATUS = (WORDS > 0) @ np.array([1, 2, 4])


def protocol(root):
    spec = read(config.ROOT / 'configs/grpo_stage13.json')
    if (root / 'typesafe.json').exists():
        spec.update(teacher_model=read(root / 'typesafe.json')['model'], provider='typesafe')
    if (root / 'conditional.json').exists():
        options = read(config.ROOT / 'configs/grpo_stage13_conditional.json')
        seal(root / 'conditional.json', options)
        spec.update(options)
        del spec['control_weight']
        spec['criteria']['diagnostic'] = (
            'Verify both signs of the clipped objective by finite enumeration and report per-position conditional variance. No auxiliary advantage.'
        )
    if (root / 'response.json').exists():
        phase = read(config.ROOT / 'configs/grpo_stage13_response.json')
        seal(root / 'response.json', phase)
        spec.update(phase)
        spec['criteria']['scope'] = (
            'Continue on the original eight training geometries. Evaluate only the new eight target geometries. No teacher during deployment.'
        )
    seal(root / 'protocol.json', spec)
    return spec


def put(word, axis, bit):
    if axis == EMPTY or bit is None or WORDS[word, axis]:
        return int(word)
    return int(word + (bit + 1) * POWERS[axis])


def receive(archive, early, late):
    # archive, early and late: [scene, target, axis], -1 means no reading.
    g = len(archive)
    shape = (g, 8, 4, 4, 4)  # geometry, requested archive, B receipt, C receipt, target
    memory = np.zeros(shape, dtype=np.int64)
    for axis in range(3):
        value = np.where(
            OCCUPIED[None, :, None, None, None, axis], archive[:, None, None, None, :, axis] + 1, 0
        )
        for emitter, sensor in [(2, early), (3, late)]:
            source = np.arange(4).reshape([4 if j == emitter else 1 for j in range(5)])
            value = np.where((value == 0) & (source == axis), sensor[:, None, None, None, :, axis] + 1, value)
        memory += value * POWERS[axis]
    return memory


class HarbourGraph:
    def __init__(self, root: Path, split: str, only=None):
        self.spec = protocol(root)
        self.scene_spec, table = registry(root)
        self.source = root.parent if self.spec.get('estimator') == 'conditional' else root
        if split == 'test' and 'continuation' in self.spec:
            self.source = root
        self.keys = [k for k, v in table.items() if v['split'] == split and (only is None or k in only)]
        source_table = read(self.source / 'geometry.json')['layouts']
        if any(source_table[k] != table[k] for k in self.keys):
            raise ValueError('Different source geometry')
        self.layouts = [table[k] for k in self.keys]
        self.sources = {}
        self.views = []
        g = len(self.keys)
        self.scans = np.full((3, g, 4, 3), -1, dtype=np.int64)
        self.hits = np.zeros((g, 4, 4), dtype=float)
        for i, (key, layout) in enumerate(zip(self.keys, self.layouts, strict=True)):
            row = []
            for y in range(4):
                file = self.source / 'views' / key / str(y) / 'views.json'
                self.sources[str(file.relative_to(self.source))] = digest(file)
                exposure = read(file)
                row.append(exposure)
                for j, (n, offset) in enumerate([('B', 3), ('B', 0), ('C', 0)]):
                    for leg, axis in enumerate(layout['axes'][n]):
                        bit = exposure[n][offset + leg]['bit']
                        if bit is not None:
                            self.scans[j, i, y, axis] = bit
                self.hits[i, y] = [v['success'][y] for v in exposure['terminal']]
            self.views.append(row)
        self.memory = receive(*self.scans)
        self.status = STATUS[self.memory]
        self.base = self.status[:, :, EMPTY, EMPTY]
        self.readable = np.concatenate([self.scans[1:] >= 0, np.zeros((2, g, 4, 1), bool)], -1)
        self.cost = self.spec['leg_cost'] * (np.arange(4) != WAIT)
        # Expose no availability labels to the actor. A requested sensor can fail.
        self.valid = np.array(CODES)

    def record(self, g, y, n, axis, archive=False):
        if axis == WAIT:
            return None
        k = self.layouts[g]['axes'][n].index(axis)
        j = k + 3 * int(archive)
        view = self.views[g][y]
        return dict(leg=k, **view[n][j], frame=view['checks'][j][n]['fresh_digest'][:16])


@dataclass
class Batch:
    g: np.ndarray  # [pair]
    h: np.ndarray  # [pair,2]
    q: np.ndarray  # [pair,2 providers,4 actions including wait]

    def __len__(self):
        return len(self.g)

    def to_dict(self):
        return {k: v.tolist() for k, v in vars(self).items()}


def links(rng, n, holdout=False):
    # A shared forecast per option. No correlation with berth, archive, or observations.
    lo, hi = (0.03, 0.995) if holdout else (0.09, 0.97)
    q = rng.uniform(lo, hi, (n, 2, 3))
    for i in range(n):
        kind = int(rng.integers(5))
        if kind < 2:
            q[i, kind] = rng.uniform(0.04 if holdout else 0.08, 0.35, 3)
            q[i, 1 - kind] = rng.uniform(0.68, hi, 3)
        if kind == 2:
            q[i] = rng.uniform(0.71, hi, (2, 3))
        if kind == 3:
            # Two complementary strong channels with occasional competition.
            x, y = rng.choice(3, 2, replace=False)
            q[i, :, x] = rng.uniform(0.82, hi, 2)
            q[i, 1, y] = rng.uniform(0.03, 0.18)
            q[i, 0, y] = rng.uniform(0.64, 0.89)
    return np.pad(q.round(4), ((0, 0), (0, 0), (0, 1)))


def training_batch(env, rng):
    n = env.spec['pairs']
    g = rng.permutation(np.arange(n) % len(env.keys))
    histories = []
    for i in range(n):
        x, y, z = 1 << rng.permutation(3)
        h = [[0, x], [x, y], [x, x + y], [0, x + y], [x, z], [0, z], [x + y, y], [0, y]][i % 8]
        histories.append(h[::-1] if rng.random() < 0.35 else h)
    return Batch(g, np.array(histories), links(rng, n))


class Team(nn.Module):
    """Shared scout network, and an independent receiver with a six-bit input."""

    def __init__(self):
        super().__init__()
        self.register_buffer('known', torch.tensor(OCCUPIED, dtype=torch.float32))
        self.register_buffer(
            'words', torch.tensor(np.concatenate([WORDS == 1, WORDS == 2], 1), dtype=torch.float32)
        )
        self.encode = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.read = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        self.wait = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        self.berth = nn.Sequential(
            nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 4)
        )

    def scout(self, known, own, later, first):
        inputs = torch.stack(torch.broadcast_tensors(known, own, later, first), dim=-1)
        encoded = self.encode(inputs)
        total = encoded.sum(-2)
        flight = self.read(torch.cat([encoded, total.unsqueeze(-2).expand_as(encoded)], -1)).squeeze(-1)
        return torch.cat([flight, self.wait(total)], -1)

    def forward(self, rates):
        # Enumerating each possible receipt avoids feeding sampled suffix state into B.
        own = rates[:, :, :3].unsqueeze(2)
        later = torch.stack([own[:, 1], torch.zeros_like(own[:, 1])], 1)
        first = rates.new_tensor([1.0, 0.0])[None, :, None, None]
        scout = self.scout(self.known[None, None], own, later, first)
        return scout, self.berth(self.words)

    @torch.no_grad()
    def freeze(self, batch):
        s, a = self(torch.as_tensor(batch.q, dtype=torch.float32))
        return Frozen(s.softmax(-1).double().numpy(), a.softmax(-1).double().numpy())


@dataclass
class Frozen:
    scout: np.ndarray  # [pair,provider,status,action]
    berth: np.ndarray  # [word,action]


def sample(prob, rng):
    return np.minimum((rng.random(prob.shape[:-1] + (1,)) >= prob.cumsum(-1)).sum(-1), prob.shape[-1] - 1)


def action_path(env, batch, old, y, rng):
    """Fresh GRPO rollouts. y has shape [pairs, histories, group]."""
    idx = np.arange(len(batch))[:, None, None]
    g, h = batch.g[:, None, None], batch.h[:, :, None]
    initial = env.base[g, h, y]
    b = sample(old.scout[idx, 0, initial], rng)
    sent_b = (rng.random(y.shape) < batch.q[idx, 0, b]) & env.readable[0, g, y, b]
    rb = np.where(sent_b, b, EMPTY)
    ack = env.status[g, h, rb, EMPTY, y]
    c = sample(old.scout[idx, 1, ack], rng)
    sent_c = (rng.random(y.shape) < batch.q[idx, 1, c]) & env.readable[1, g, y, c]
    rc = np.where(sent_c, c, EMPTY)
    word = env.memory[g, h, rb, rc, y]
    a = sample(old.berth[word], rng)
    success = env.hits[g, y, a]
    return dict(
        initial=initial,
        b=b,
        rb=rb,
        ack=ack,
        c=c,
        rc=rc,
        word=word,
        a=a,
        target=y,
        success=success,
        utility=success - env.cost[b] - env.cost[c],
    )


def load_actor(path):
    weights = torch.load(path, weights_only=True, map_location='cpu')
    if 'after' in weights:
        from uav_search.stage13_response import ResponseTeam

        actor = ResponseTeam()
    else:
        actor = Team()
    actor.load_state_dict(weights)
    return actor.eval()
