"""Continuation focused on how a later scout can compensate for a skipped flight."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from uav_search import config
from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_scene import registry
from uav_search.stage13_task import (
    EMPTY,
    STATUS,
    Batch,
    Team,
    protocol,
    put,
    training_batch,
)


def prepare(base):
    root = base / 'response'
    root.mkdir(exist_ok=True)
    if (base / 'final' / 'typesafe.json').exists():
        seal(root / 'typesafe.json', read(base / 'final' / 'typesafe.json'))
    for name in ['conditional.json', 'teacher.json', 'teacher-inputs.json']:
        seal(root / name, read(base / 'final' / name))
    seal(root / 'response.json', read(config.ROOT / 'configs/grpo_stage13_response.json'))
    spec = protocol(root)
    registry(root)
    if digest(root / 'teacher.json') != read(base / 'final' / 'training-inputs.json')['teacher']:
        raise ValueError('Changed teacher')
    checkpoint = read(base / 'final' / 'frozen.json')
    for seed in spec['seeds']:
        if digest(base / 'final' / str(seed) / 'actor.pt') != checkpoint['weights'][str(seed)]:
            raise ValueError('Parent changed')
    seal(
        root / 'parent.json',
        dict(actors=checkpoint['weights'], record=digest(base / 'final' / 'frozen.json')),
    )


def pairs(env, rng):
    data = training_batch(env, rng)
    n = len(data) // 2
    # Include singleton pairs differing only in which other dimension is known.
    # The pilot doesn't get a target index, a label, or a preferred action.
    for i in range(n):
        x, y, z = rng.permutation(3)
        data.h[i] = [1 << y, 1 << z][:: 1 if i % 2 else -1]
        data.q[i, 0, [x, y, z]] = rng.uniform([0.24, 0.04, 0.04], [0.93, 0.48, 0.48])
        data.q[i, 1, [x, y, z]] = rng.uniform([0.06, 0.65, 0.06], [0.65, 0.999, 0.65])
    return Batch(data.g, data.h, data.q.round(4))


class ResponseTeam(Team):
    """The early scout can locally predict C's response from public information.

    An on-board copy of C predicts the chance of flying and of delivering after
    either receipt. A learned potential maps those forecasts to action logits.
    No route value or label is an input to either policy.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer('after', (torch.arange(8)[:, None] | (1 << torch.arange(3))))
        self.response = nn.Sequential(
            nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.propensity = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        for m in (self.propensity, self.response):
            nn.init.normal_(m[-1].weight, std=0.02)
            nn.init.zeros_(m[-1].bias)

    def forward(self, rates):
        late = rates[:, 1, None, :3]
        c = self.scout(self.known[None], late, torch.zeros_like(late), rates.new_tensor(0.0))
        pc = c.softmax(-1)
        wait = pc[..., 3]
        arrive = (pc[..., :3] * late).sum(-1)
        occupancy = self.known.sum(-1).expand_as(arrive) / 3
        context = torch.stack((occupancy, wait, arrive, occupancy * arrive), -1)
        latent = self.response(context).squeeze(-1)
        transition = latent[:, self.after] - latent[..., None]
        early = rates[:, 0, None, :3] * transition
        logits = 24.0 * (early + self.propensity(context))
        b = torch.cat((logits, torch.zeros_like(logits[..., :1])), -1)
        return torch.stack([b, c], 1), self.berth(self.words)


def initialize(root, seed):
    model = ResponseTeam()
    source = root.parent / 'final' / str(seed) / 'actor.pt'
    if digest(source) != read(root / 'parent.json')['actors'][str(seed)]:
        raise ValueError('Different parent')
    prior = torch.load(source, map_location='cpu', weights_only=True)
    model.load_state_dict(dict(model.state_dict(), **prior))
    return model


def projection(words, mass, values, pc, q, cost):
    """Judgment-only prediction for a flight and its entire response suffix."""

    def expect(w, j, v):
        both = [put(w, j, i) for i in (0, 1)]
        s = mass[both].sum()
        if s < 1e-8:
            return v(w)
        return sum(mass[k] * v(k) for k in both) / s

    def follower(w):
        options = [q[1, c] * (expect(w, c, values.__getitem__) - values[w]) - cost for c in range(3)]
        return values[w] + pc[STATUS[w], :3] @ options

    effects = []
    for w in words:
        base = follower(w)
        effects.append([float(q[0, b] * (expect(w, b, follower) - base) - cost) for b in range(3)])
    return np.array(effects)


def suggest(prediction, mass, values, pc, q, spec):
    words = [v['words'][0] for v in prediction['views'].values()]
    forecast = projection(words, mass, values, pc, q, spec['leg_cost'])
    # Do not use the hidden outcomes or the actual B choice. Search all three
    # available legs, including ones omitted by the sampled exploratory path.
    delta = forecast[0] - forecast[1]
    priority = np.abs(delta)
    # Prioritize large predicted gaps for dimensions still absent in both histories.
    shared = [all(put(w, b, 0) != w for w in words) for b in range(3)]
    if any(shared) and max(priority[shared]) >= spec['response_floor']:
        priority = np.where(shared, priority, -1.0)
    b = int(priority.argmax())
    prediction['response'] = forecast.tolist()
    if priority[b] >= spec['response_floor']:
        direction = 'up' if delta[b] > 0 else 'down'
        prediction['chosen'].append(f'response_{b}_{direction}')


def check_response(test, name, spec):
    """Full physical-action effect vs holding, integrated over unknown targets."""
    _, idx, direction = name.split('_')
    b = int(idx)
    if not 0 <= b <= 2 or direction not in ['up', 'down']:
        raise ValueError('Bad proposed flight')
    g = test.g

    def follow(h, rb):
        w = test.env.memory[g, h, rb]
        arrivals = (test.policy[w] * test.env.hits[g]).sum(-1).T
        u = arrivals[:, EMPTY, None] + test.q[1] * (arrivals - arrivals[:, EMPTY, None]) - test.env.cost
        return (test.pc[test.env.status[g, h, rb, EMPTY]] * u).sum(-1)

    effects = [
        float((test.q[0, b] * (follow(h, b) - follow(h, EMPTY))).mean() - test.env.cost[b]) for h in test.h
    ]
    delta = (effects[0] - effects[1]) * (1 if direction == 'up' else -1)
    terms = [(j, 0, b, e) for j, e in enumerate(effects)] if delta >= spec['response_floor'] else []
    return terms, effects


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    prepare(p.parse_args().base)
