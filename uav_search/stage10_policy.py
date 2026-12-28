"""Shared egocentric controller. No future images, absolute coordinates, sector IDs or outcomes in logits."""

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from uav_search.grpo_stage6 import read
from uav_search.stage10_scene import NAMES, REL, STEPS, neighbor, point

DIM = 22
TURNS = ('straight', 'left', 'right', 'back')


@dataclass(frozen=True)
class State:
    # codes are source*64 + node*4 + facing. -1 denotes a suspended aircraft.
    poses: tuple
    log: tuple
    # individual delivery edits: (time,source,recipient,packet); -1 withdraws a packet
    edits: tuple = ()

    def deliver(self, t, s, r, packet):
        return replace(self, edits=(*self.edits, (t, s, r, packet)))

    def read(self, r):
        stream = np.array(self.log, dtype=int)
        for t, s, dest, packet in self.edits:
            if r == dest:
                stream[t, s] = packet
        return stream


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(DIM, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh())
        self.actor = nn.Linear(32, 1)
        self.feasible = nn.Linear(32, 1)

    def forward(self, x):
        z = self.trunk(x)
        can = self.feasible(z).squeeze(-1)
        # The four-step forecast has its own supervision, independent of policy gradients.
        logits = self.actor(z).squeeze(-1) + can.detach().sigmoid()
        return logits.masked_fill(x[..., 0] < 0.5, -1e8), can


def load_actor(path):
    model = Controller()
    model.load_state_dict(torch.load(Path(path), map_location='cpu', weights_only=True))
    return model.eval()


def starts(seed, n, world):
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(world.valid[j : j + 64]) + j for j in range(0, 192, 64)]
    return [tuple(int(rng.choice(pool)) for pool in pools) for _ in range(n)]


def initial(poses):
    return State(poses, (poses,))


def utility(result, tick):
    if result == 'correct':
        return 1.0 - 0.2 * tick / 12
    return {'wrong': -0.45, 'timeout': 0.0, 'safety': -1.0}[result]


class World:
    def __init__(self, root, spec, split, *, geometry_only=False):
        self.spec = spec
        self.centres = np.asarray(spec['sectors'][split])
        self.xy = np.array([point(c, node)[:2] for c in self.centres for node in range(16) for _ in range(4)])
        self.data = [[] for _ in range(192)]
        self.term = [None] * 192
        self.move = np.full((192, 4), -1, int)
        self.signal = np.zeros((192, 193, 4, 3), np.float32)
        self.aim = STEPS[(np.arange(192)[:, None] + REL) % 4].astype(np.float32)
        self.road = np.zeros((192, 4), np.float32)
        for i in range(64):
            records = read(root / split / f'{i:02}.json')
            for j, n in enumerate(NAMES):
                rec = records[n]
                code = 64 * j + i
                if not np.allclose(self.xy[code], rec['xyz'][:2]) or rec['yaw'] != 90 * (i % 4):
                    raise ValueError('Frame mismatch')
                if not geometry_only:
                    self.insert(code, rec['message'])
                    self.term[code] = rec['terminal']
                target = neighbor(i // 4, i % 4)
                if not rec['blocked'] and target >= 0:
                    for yaw in range(4):
                        self.move[
                            64 * j + i // 4 * 4 + yaw, REL.tolist().index(((i % 4 - yaw + 1) % 4) - 1)
                        ] = 64 * j + 4 * target + i % 4
        # Repeatedly remove routes to trapped nodes using geometry alone.
        while True:
            self.valid = (self.move >= 0).any(1)
            trapped = (self.move >= 0) & ~self.valid[self.move]
            if not trapped.any():
                break
            self.move[trapped] = -1
        if not self.valid.reshape(3, 64).any(1).all():
            raise ValueError('No navigable sector')
        for v in range(192):
            for a, dest in enumerate(self.move[v]):
                if dest >= 0:
                    self.road[v, a] = float(np.mean(self.move[dest] >= 0))
        self.features = lru_cache(12000)(self._features)

    def insert(self, code, packet):
        self.data[code] = packet
        out = self.signal[:, code]
        out.fill(0)
        for c in packet:
            diff = np.asarray(c['xy']) - self.xy
            dist = np.linalg.norm(diff, axis=1).clip(0.1)
            angles = (diff[:, None, :] * self.aim).sum(-1) / dist[:, None]
            alignment = angles.clip(0) * c['score']
            if c['label'] == 'boat':
                out[:, :, 0] = np.maximum(out[:, :, 0], alignment)
                quality = np.exp(-np.abs(dist - 15.0) / 14.0 - c['spread'] / 15.0)
                out[:, :, 1] = np.maximum(out[:, :, 1], alignment * quality[:, None])
            else:
                out[:, :, 2] = np.maximum(out[:, :, 2], alignment)
        if hasattr(self, 'features'):
            self.features.cache_clear()

    def _features(self, state):
        poses = np.asarray(state.poses)
        t = len(state.log) - 1
        f = np.zeros((3, 4, DIM), np.float32)
        need = np.empty(3)
        for j, p in enumerate(poses):
            history = state.read(j)
            own = history[:, j]
            others = history[:, [k for k in range(3) if k != j]]
            dest = self.move[p]
            f[j, :, 0] = dest >= 0
            f[j, :, 1] = self.road[p]
            f[j, :, 2] = (dest[:, None] == own[None, :]).any(1)
            f[j, :, 3] = (dest[:, None] // 4 == own[None, :] // 4).sum(1).clip(0, 3) / 3
            f[j, :, 4] = (1.0, 0.0, 0.0, -1.0)
            f[j, :, 5] = t / self.spec['ticks']
            f[j, :, 6:9] = self.signal[p, own].max(0)
            f[j, :, 9:12] = self.signal[p, others[-1]].max(0)
            if t:
                f[j, :, 12:15] = self.signal[p, others[:-1].ravel()].max(0)
            f[j, :, 15] = self.signal[p, others.ravel(), :, 1].mean(0)
            f[j, :, 16] = self.signal[p, own[-1], :, 1]
            f[j, :, 17] = np.minimum(f[j, :, 7], np.maximum(f[j, :, 10], f[j, :, 13]))
            need[j] = 1 - f[j, :, [7, 10, 13]].max()
        for i, p in enumerate(poses):
            for j, q in enumerate(poses):
                if i == j:
                    continue
                diff = self.xy[q] - self.xy[p]
                align = (self.aim[p] @ diff / np.linalg.norm(diff)).clip(0)
                f[i, :, 18] += align * 0.5
                f[i, :, 19] += align * need[j] * 0.5
                f[i, :, 20] += need[j] * 0.5
                f[i, :, 21] += f[j, :, 0].mean() * 0.5
        return f

    def step(self, state, actions, only=None):
        poses = list(state.poses)
        new = [-1] * 3
        for j, p in enumerate(poses):
            if only is None or j == only:
                dest = int(self.move[p, actions[j]])
                if dest < 0:
                    raise ValueError('Illegal action')
                new[j] = poses[j] = dest
        nxt = State(tuple(poses), (*state.log, tuple(new)), state.edits)
        hits = [
            (self.term[v]['hit']['confidence'], j, v)
            for j, v in enumerate(new)
            if v >= 0 and self.term[v]['hit']
        ]
        if hits:
            _, winner, v = max(hits)
            return nxt, 'correct' if self.term[v]['success'] else 'wrong', winner
        return nxt, ('timeout' if len(state.log) >= self.spec['ticks'] else None), None


class Rollouts:
    def __init__(self, world, model):
        self.world, self.model = world, model
        self.policy = lru_cache(12000)(self._policy)

    @torch.no_grad()
    def _policy(self, state):
        logits, can = self.model(torch.from_numpy(self.world.features(state)))
        return logits.softmax(-1).numpy(), can.sigmoid().numpy()

    def play(self, state, rng, greedy=False, forced=None):
        trajectory = []
        while True:
            p, _ = self.policy(state)
            if greedy:
                acts = p.argmax(1)
            else:
                cdf = p.cumsum(1, dtype=float)
                acts = (rng.random((3, 1)) * cdf[:, -1:] >= cdf).sum(1)
            if forced is not None:
                acts = np.array(forced)
                forced = None
            after, result, winner = self.world.step(state, acts)
            trajectory.append((state, tuple(map(int, acts)), after))
            if result:
                ticks = len(after.log) - 1
                return trajectory, dict(
                    result=result, ticks=ticks, winner=winner, reward=utility(result, ticks)
                )
            state = after

    def response(self, state, r, depth):
        # Controlled channel: only the receiver continues, with fresh observations from the graph.
        p = self.policy(state)[0][r]
        q = np.zeros(4)
        for a in np.flatnonzero(p):
            nxt, result, _ = self.world.step(state, [a] * 3, only=r)
            if result:
                q[a] = float(result == 'correct')
            elif depth > 1:
                q[a] = self.response(nxt, r, depth - 1)[1]
        return q, float(p @ q)


def evaluate(world, model, poses):
    engine = Rollouts(world, model)
    runs = []
    for pose in poses:
        trajectory, outcome = engine.play(initial(pose), None, True)
        events = []
        for state, actions, nxt in trajectory:
            probs, can = engine.policy(state)
            events.append(
                dict(
                    start=state.poses,
                    actions=actions,
                    end=nxt.poses,
                    probs=probs.tolist(),
                    forecast=can.tolist(),
                )
            )
        runs.append(dict(**outcome, start=pose, trace=events))
    return runs
