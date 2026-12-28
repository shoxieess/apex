"""Selective conditional expectation of clipped leave-one-out GRPO.

A verified pilot identifies a coarse action event (a flight or its reference)
*before* seeing any optimizer draws. When the drawn action is in that event,
integrate the fine action and all its descendants, keeping other group members
fixed. This is local Rao-Blackwellization, with no added reward or critic.
"""

import numpy as np
import torch

from uav_search.stage13_task import EMPTY, STATUS, WAIT


def partitions(details):
    mask = np.zeros((len(details), 2, 5, 4), bool)
    for i, record in enumerate(details):
        for name, terms in record['verified'].items():
            for j, p, a, _ in terms:
                reference = WAIT
                if a == WAIT:
                    if name != 'ack' or p == 0:
                        raise ValueError('Unexpected hold hypothesis')
                    # The action that would most likely be flown without feedback.
                    reference = int(np.argmax(record['ack']['hidden'][:3]))
                mask[i, j, p, [a, reference]] = True
    if (mask.sum(-1) == 1).any():
        raise ValueError('Singleton branch')
    return mask


def suffix(env, batch, old, targets, mask):
    """Exact probability law over (hit, number of future scout flights).

    Prefix 0: B and the entire suffix. Prefix 1+rb: C and A only.
    C's accumulated B cost is restored from the actual draw, never inferred
    from its receipt (a dropped flight and a hold both give the empty receipt).
    """
    if not np.all(targets == targets[..., :1]):
        raise ValueError('A GRPO group must share the same mission')
    y = targets[..., 0]
    atoms = np.zeros((*mask.shape, 2, 3))
    a = old.berth / old.berth.sum(-1, keepdims=True)

    def c_value(i, j, r, c):
        g = batch.g[i]
        h = batch.h[i, j]
        z = y[i, j]
        before = env.memory[g, h, r, EMPTY, z]
        after = env.memory[g, h, r, c, z]
        q = batch.q[i, 1, c] * env.readable[1, g, z, c]
        p = (1.0 - q[..., None]) * a[before] + q[..., None] * a[after]
        return (p * env.hits[g, z]).sum(-1)

    i, j, r, c = np.nonzero(mask[:, :, 1:])
    if len(i):
        v = c_value(i, j, r, c)
        legs = (c != WAIT).astype(int)
        atoms[i, j, r + 1, c, 1, legs] = v
        atoms[i, j, r + 1, c, 0, legs] = 1.0 - v
    i, j, b = np.nonzero(mask[:, :, 0])
    if len(i):
        g, h, z = batch.g[i], batch.h[i, j], y[i, j]
        qb = batch.q[i, 0, b] * env.readable[0, g, z, b]
        for rb, pb in [(b, qb), (np.full_like(b, EMPTY), 1 - qb)]:
            pc = old.scout[i, 1, STATUS[env.memory[g, h, rb, EMPTY, z]]]
            probs = pc / pc.sum(-1, keepdims=True) * pb[:, None]
            v = c_value(i[:, None], j[:, None], rb[:, None], np.arange(4))
            for leg in range(2):
                which = (np.arange(4) != WAIT) == leg
                total = (b != WAIT).astype(int) + leg
                atoms[i, j, 0, b, 1, total] += (probs[:, which] * v[:, which]).sum(-1)
                atoms[i, j, 0, b, 0, total] += (probs[:, which] * (1 - v[:, which])).sum(-1)
    if not np.allclose(atoms.sum((-2, -1)), mask, rtol=0, atol=1e-10):
        raise ValueError('Invalid conditional return distribution')
    return atoms


def signed_surrogate(ratio, positive, negative, epsilon):
    # Expectation and clipping do not commute across opposite advantage signs.
    return (positive * ratio.clamp(max=1 + epsilon) + negative * ratio.clamp(min=1 - epsilon)).sum(-1)


def coefficients(paths, old, mask, atoms, spec):
    """All coefficients and diagnostics are frozen before the first policy step."""
    reward = paths['utility']
    n = reward.shape[-1]
    peer = (reward.sum(-1, keepdims=True) - reward) / (n - 1)
    scale = spec['temperature']
    adv = (reward - peer) / scale
    i, j, _ = np.indices(reward.shape)
    p = np.stack(
        [old.scout[i, 0, paths['initial']], old.scout[i, 1, paths['ack']], old.berth[paths['word']]], -2
    )
    p = p / p.sum(-1, keepdims=True)
    actions = np.stack([paths[k] for k in ('b', 'c', 'a')], -1)
    one = np.eye(4)[actions]
    pos = one * np.maximum(adv[..., None, None], 0.0)
    neg = one * np.minimum(adv[..., None, None], 0.0)
    active = np.zeros(actions.shape, bool)
    outcomes = np.arange(2)[:, None] - spec['leg_cost'] * np.arange(3)
    second = np.zeros(actions.shape)
    for t in range(2):
        prefix = 1 + paths['rb'] if t else np.zeros_like(i)
        used = mask[i, j, prefix, actions[..., t]]
        if not used.any():
            continue
        active[..., t] = used
        idx = i[used], j[used], prefix[used]
        table = atoms[idx]
        weights = p[..., t, :][used] * mask[idx]
        weights /= weights.sum(-1, keepdims=True)
        prior_cost = spec['leg_cost'] * (paths['b'][used] != WAIT) if t else 0.0
        delta = (outcomes - (peer[used] + prior_cost)[:, None, None]) / scale
        dist = table * weights[..., None, None]
        pos[..., t, :][used] = (dist * np.maximum(0.0, delta[:, None])).sum((-1, -2))
        neg[..., t, :][used] = (dist * np.minimum(0.0, delta[:, None])).sum((-1, -2))
        magnitude = 1.0 - 2.0 * p[..., t, :][used] + (p[..., t, :][used] ** 2).sum(-1, keepdims=True)
        second[..., t][used] = ((dist * delta[:, None] ** 2).sum((-2, -1)) * magnitude).sum(-1)
    # Score gradients at the behavior logits. No model parameters involved.
    raw = (one - p) * adv[..., None, None]
    mean = pos + neg
    grad = mean - p * mean.sum(-1, keepdims=True)
    new_norm = (grad**2).sum(-1)
    if np.min((second - new_norm)[active], initial=0.0) < -1e-9:
        raise ValueError('Variance identity failed')
    changed = np.linalg.norm(grad - raw, axis=-1) > 1e-7
    flat = np.ptp(reward, axis=-1) < 1e-10
    nonzero = (np.linalg.norm(grad, axis=-1) > 1e-7) & active
    stats = dict(
        active=int(active.sum()),
        corrected=int(changed.sum()),
        flat_groups=int(flat.sum()),
        flat_recovered=int((flat & nonzero.any((-1, -2))).sum()),
        flat_active=int((active & flat[..., None, None]).sum()),
        flat_nonzero=int((nonzero & flat[..., None, None]).sum()),
        moment_before=float(second[active].sum()),
        moment_after=float(new_norm[active].sum()),
        selected_b=int(active[..., 0].sum()),
        selected_c=int(active[..., 1].sum()),
    )
    return p, pos, neg, stats


def optimize(actor, optimizer, env, batch, paths, old, details):
    spec = env.spec
    mask = partitions(details)
    atoms = suffix(env, batch, old, paths['target'], mask)
    previous, pos, neg, stats = coefficients(paths, old, mask, atoms, spec)
    i = torch.arange(len(batch))[:, None, None]
    start, ack, word = [torch.as_tensor(paths[k]) for k in ('initial', 'ack', 'word')]
    rates, prior, positive, negative = [
        torch.tensor(v, dtype=torch.float32) for v in (batch.q, previous, pos, neg)
    ]
    for _ in range(spec['epochs']):
        logits, berth = actor(rates)
        now = torch.stack([logits[i, 0, start], logits[i, 1, ack], berth[word]], -2)
        lp = now.log_softmax(-1)
        prob = lp.exp()
        objective = signed_surrogate(prob / prior.clamp_min(1e-20), positive, negative, spec['clip'])
        entropy = -(prob * lp).sum(-1)
        loss = -(objective + spec['entropy'] * entropy).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    stats.update(
        utility=float(paths['utility'].mean()),
        hit=float(paths['success'].mean()),
        route=float((paths['a'] == paths['target']).mean()),
        legs=float((paths['b'] != WAIT).mean() + (paths['c'] != WAIT).mean()),
        entropy=float(entropy.detach().mean()),
    )
    return stats, dict(partition=mask, atoms=atoms)
