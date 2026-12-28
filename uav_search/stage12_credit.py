"""Exact marginalization at nominated checkpoints. No rollout labels enter the actor input."""

from itertools import product

import numpy as np
import torch


class Responses:
    def __init__(self, env):
        self.env = env
        s = env.search
        self.mask = torch.from_numpy(s.mask)
        self.visual = env.team.visibility(torch.from_numpy(s.charts)).squeeze(-1).sigmoid()
        self.hits = torch.from_numpy(s.truth)

    def probs(self, pose, prior, packet, greedy=False):
        signal = torch.stack((prior, packet), -1).float()
        mix = self.env.team.decoder(signal).softmax(-1)
        logit = (self.visual[pose] * mix[..., None, :]).sum(-1) * 10
        logit = logit.masked_fill(~self.mask[pose], -1e8)
        if greedy:
            return torch.nn.functional.one_hot(logit.argmax(-1), self.env.search.width).float()
        return logit.softmax(-1)

    def outcomes(self, pose, prior, packet, target, rng):
        # Read the detector label for the sampled route only.
        prob = self.probs(pose, prior, packet)
        route = (rng[..., None] >= prob.double().cumsum(-1)).sum(-1)
        route = torch.minimum(route, self.mask[pose].sum(-1) - 1)
        return self.hits[pose, route, target], route

    def enumerate(self, indices, greedy):
        # Success per layout, prior condition, receiver, packet strength (empty plus four possibilities).
        env = self.env
        pose = torch.tensor(env.cameras[indices])[:, None, :, None]
        c = torch.tensor(env.prior[indices])[:, :, :, None]
        q = torch.tensor(env.q[indices]).reshape(len(indices), 4)
        q = torch.cat([torch.zeros_like(q[:, :1]), q], -1)[:, None, None, :]
        v = 0.0
        for y, u, w in product((0, 1), (-1, 1), (-1, 1)):
            orient = 1 - 2 * y
            p = self.probs(
                pose, c.expand(-1, -1, -1, 5) * (orient * u), q.expand(-1, 2, 2, -1) * (orient * w), greedy
            ).double()
            hit = self.hits[pose, :, y]
            v = v + (p * hit).sum(-1) * (1 + u * c) * (1 + w * q) / 8
        return v.numpy()


class Verifier:
    def __init__(self, responses, indices, greedy=False):
        self.ids = np.asarray(indices, dtype=int)
        env = responses.env
        self.spec = env.spec
        v = responses.enumerate(self.ids, greedy)
        q = env.q[self.ids]
        link = env.link[self.ids]
        recipient = env.follow[self.ids]
        # layout, history, first action, receipt, keep flying, channel (joint, focal receiver,
        # joint without first packet, focal receiver without first packet).
        self.table = np.zeros((len(indices), 2, 2, 2, 2, 4))
        ix = np.arange(len(indices))
        for a, ack, fly in product(range(2), repeat=3):
            for delivered in range(fly + 1):
                mass = link[:, a, 1] if delivered else (1 - link[:, a, 1] if fly else np.ones(len(ix)))
                vals = []
                for remove in (False, True):
                    keys = np.zeros((len(ix), 2), int)
                    if ack and not remove:
                        keys[:, a] = 1 + 2 * a
                    if delivered:
                        j = recipient[:, a]
                        replace = (keys[ix, j] == 0) | (q[:, a, 1] > q[:, a, 0])
                        keys[ix[replace], j[replace]] = 2 + 2 * a
                    x, y = [v[ix, :, k, keys[:, k]] for k in (0, 1)]
                    vals.extend([x * y - fly * env.cost, (x, y)[a]])
                self.table[:, :, a, ack, fly] += np.stack(vals, -1) * mass[:, None, None]
        self.receipt = np.stack((1 - link[:, :, 0], link[:, :, 0]), -1)[:, None, :, :]
        self.silent = v[..., 0].prod(-1)

    def values(self, cont=0.5):
        # Keep movement, acknowledged delivery and suffix policy identical when removing a packet.
        weights = np.broadcast_to(cont, self.table.shape[:-2])
        x = (
            (self.table[..., 0, :] * (1 - weights[..., None]) + self.table[..., 1, :] * weights[..., None])
            * self.receipt[..., None]
        ).sum(3)
        team = x[..., 0]
        net = team - x[..., 2]
        gain = x[..., 1] - x[..., 3]
        gap = team[..., 0] - team[..., 1]
        change = gap[:, 0] - gap[:, 1]
        best = (gap < 0).astype(int)
        ix = np.arange(len(best))[:, None]
        h = np.arange(2)
        strength = np.minimum.reduce([net[ix, h, best], gain[ix, h, best], abs(gap)])
        gate = strength >= self.spec['effect_floor']
        conditional = (abs(change) >= self.spec['interaction_floor']) & gate.any(1)
        return dict(
            team=team,
            gain=gain,
            net=net,
            gap=gap,
            change=change,
            strength=strength,
            gate=gate,
            conditional=conditional,
        )

    def utility(self, choice, cont):
        team = self.values(cont)['team']
        flight = (cont * self.receipt).sum(-1)
        value = (team * choice).sum(-1)
        extra = (flight * choice).sum(-1)
        return value, value + self.spec['second_cost'] * extra, extra

    def best_utility(self):
        return (self.table[..., 0].max(-1) * self.receipt).sum(-1).max(-1)


def rule(env):
    # First observation and option value, using the visible (predicted) coverage only.
    x = env.x.astype(float)

    def potential(prior, q, link, reach, other):
        return np.maximum(q - prior, 0) * link * reach * other * 0.5

    a, b = x[..., 0], x[..., 1]
    first = potential(a, x[..., 2], x[..., 3], x[..., 7], x[..., 15])
    repeat = potential(a, x[..., 4], x[..., 5], x[..., 7], x[..., 15])
    repeat = repeat * (1 - x[..., 3]) + x[..., 3] * potential(
        np.maximum(a, x[..., 2]), x[..., 4], x[..., 5], x[..., 7], x[..., 15]
    )
    other = potential(b, x[..., 4], x[..., 5], x[..., 14], x[..., 8])
    score = first + 0.5 * (x[..., 6] * repeat + (1 - x[..., 6]) * other)
    return score, first
