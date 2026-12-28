"""Follow-up: mine the second decision under paired receipt histories, on a new split."""

import numpy as np
import torch

from uav_search.stage12_credit import Responses, Verifier
from uav_search.stage12_mining import predict, scores
from uav_search.stage12_task import Mission, seal


def second_values(probe):
    return probe.table[..., 1, 0] - probe.table[..., 0, 0]


def critical(delta, spec):
    high = delta.max((1, 3))
    low = delta.min((1, 3))
    return ((high >= spec['effect_floor']) & (low <= -spec['effect_floor'])).any(1)


def action_features(env, s):
    # layout x history x first move x packet receipt. Compare the reachable extension with stop.
    x = env.x[..., None, :]
    repeat = x[..., 6]
    prior = np.where(repeat, x[..., 0], x[..., 1])
    ack = np.arange(2)
    known = np.maximum(prior, repeat * x[..., 2] * ack)
    reach = np.where(repeat, x[..., 7], x[..., 14])
    other = np.where(repeat, x[..., 15], x[..., 8])
    rule = 0.5 * np.maximum(x[..., 4] - known, 0) * x[..., 5] * reach * other - env.cost
    rows = np.broadcast_to(x, (*s.shape, x.shape[-1]))
    visible = np.concatenate(
        (rows, known[..., None], rule[..., None], np.broadcast_to(ack, s.shape)[..., None]), -1
    )
    teacher = np.stack([s, s[..., ::-1], s[:, ::-1], s - s[..., ::-1], s - s[:, ::-1], s * s], -1)
    return visible, teacher, rule


def rank_rescue(root, env):
    calib = Mission(root, 'calib', rescue=True)
    delta = second_values(Verifier(Responses(calib), np.arange(calib.n)))
    seal(
        root / 'calib' / 'verification.json',
        dict(delta=delta.tolist(), critical=critical(delta, env.spec).tolist()),
    )
    s = scores(root, env)
    f, j, rule = action_features(env, s)
    f0, j0, _ = action_features(calib, scores(root, calib))

    def fit(train, x):
        return predict(
            train.reshape(-1, train.shape[-1]), x.reshape(-1, x.shape[-1]), delta.ravel(), env.spec['ridge']
        ).reshape(s.shape)

    def both(t):
        return fit(np.concatenate((f0, j0), -1), np.concatenate((f, t), -1))

    perm = np.random.default_rng(12911).permutation(env.n)

    def priority(y):
        return np.minimum(y.max((1, 3)), -y.min((1, 3))).max(-1)

    estimates = dict(
        raw=s - 0.5, rule=rule, features=fit(f0, f), jev=fit(j0, j), fusion=both(j), shuffle=both(j[perm])
    )
    ranks = {k: priority(y) for k, y in estimates.items()}
    ranks['first_only'] = ranks['fusion']
    seal(root / env.split / 'estimates.json', {k: v.tolist() for k, v in estimates.items()})
    seal(root / env.split / 'priorities.json', {k: v.tolist() for k, v in ranks.items()})
    return ranks, None


def sample_indices(env, selected, rng):
    size = env.spec['minibatch']
    pool = torch.randperm(env.n, generator=rng)
    ix = torch.randperm(max(len(selected), 1), generator=rng)
    if len(selected) == 0 or len(selected) == env.n:
        return pool[:size]
    k = int(env.spec['mix_ratio'] * size)
    return torch.cat([pool[: size - k], torch.tensor(selected)[ix[:k]]])


def correct(adv, probe, ids, cont, a, r, b, spec):
    # Only update the visited first action and actual ACK. Difference includes extra-leg cost.
    pos, selected = np.nonzero(ids.numpy()[:, None] == probe.ids[None, :])
    d = torch.tensor(second_values(probe)[selected], dtype=torch.float32).flatten(-2)
    key = 2 * a[pos] + r[pos]
    diff = d.gather(-1, key)
    old = cont[pos].flatten(-2).gather(-1, key)
    residual = (b[pos] - old) * diff / diff.abs().clamp_min(spec['second_cost'])
    mix = spec['weight_second']
    adv[pos, :, :, 1] = (1 - mix) * adv[pos, :, :, 1] + mix * residual
    return d.tolist()
