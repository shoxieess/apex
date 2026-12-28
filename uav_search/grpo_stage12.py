"""Causal action credit in GRPO with a fixed budget of verified scout actions."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage10 import save
from uav_search.grpo_stage11 import mlp
from uav_search.mediation_grpo import digest
from uav_search.stage12_credit import Responses, Verifier
from uav_search.stage12_mining import rank, select
from uav_search.stage12_rescue import correct, rank_rescue, sample_indices
from uav_search.stage12_task import Mission, seal


class Scout(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = mlp(16, 3)

    def forward(self, x):
        z = self.policy(x)
        # Two candidate first legs, then one binary decision conditioned on delivery status.
        return z[..., 0].softmax(-1), z[..., 1:].sigmoid()


def load_scout(path):
    model = Scout()
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


class Rollouts:
    def __init__(self, env):
        self.env = env
        self.responses = Responses(env)
        for key in ('x', 'q', 'link', 'follow', 'prior', 'cameras'):
            setattr(self, key, torch.from_numpy(getattr(env, key)))

    @torch.no_grad()
    def sample(self, ids, p, cont, rng):
        # Common random numbers across arms, and across the two histories in each group.
        n = len(ids)
        z = torch.rand(12, n, 1, self.env.spec['group'], generator=rng, dtype=torch.float64)
        first = (z[0] >= p[:, :, 0, None]).long()
        idx = ids[:, None, None]
        ack = (z[1] < self.link[idx, first, 0]).long()
        row = torch.arange(n)[:, None, None]
        hist = torch.arange(2)[None, :, None]
        more = (z[2] < cont[row, hist, first, ack]).long()
        sent = (z[3] < self.link[idx, first, 1]) & more.bool()
        # Independent target and sensor draws. Repeated measurements retain the stronger packet.
        target = (torch.stack((z[4], z[5]), -1) < 0.5).long().expand(-1, 2, -1, -1)
        direction = 1 - 2 * target
        prior = self.prior[ids][:, :, None, :]

        def signed(strength, uniform):
            return strength * torch.where(uniform < (1 + strength) / 2, 1.0, -1.0)

        own = direction * signed(prior, torch.stack((z[6], z[7]), -1))
        one = signed(self.q[idx, first, 0], z[8]) * ack
        two = signed(self.q[idx, first, 1], z[9]) * sent
        recipient = self.follow[idx, first]
        msg1 = one[..., None] * (first[..., None] == torch.arange(2))
        msg2 = two[..., None] * (recipient[..., None] == torch.arange(2))
        packet = direction * torch.where(msg1.abs() >= msg2.abs(), msg1, msg2)
        hit, route = self.responses.outcomes(
            self.cameras[ids][:, None, None, :], own, packet, target, torch.stack((z[10], z[11]), -1)
        )
        success = hit.prod(-1)
        reward = success - self.env.cost * more
        return first, ack, more, route, success, reward


def probability(p, cont, a, r, b):
    p0 = p.gather(-1, a)
    tmp = cont.flatten(-2).gather(-1, 2 * a + r)
    return torch.stack((p0, torch.where(b.bool(), tmp, 1 - tmp)), -1)


def group_advantage(reward):
    return (reward - reward.mean(-1, keepdim=True)) / reward.std(-1, unbiased=False, keepdim=True).clamp_min(
        1e-6
    )


def credit(arm, spec, probe, cont, ids, raw):
    # Only selected layouts are enumerated. Stop gradients at the old continuation policy.
    gap = np.zeros((len(ids), 2))
    weight = np.zeros_like(gap)
    trace = {}
    if arm == 'score':
        gap[:] = raw[ids.numpy()]
        weight[:] = 0.5
    elif probe is not None:
        pos, selected = np.nonzero(ids.numpy()[:, None] == probe.ids[None, :])
        if len(pos):
            # Reuse only the cached transition kernels. Refresh values for every on-policy occurrence.
            local = np.full((*probe.table.shape[:3], 2), 0.5)
            local[selected] = cont[pos].numpy()
            labels = probe.values(local)
            gap[pos] = labels['gap'][selected]
            gate = labels['gate'][selected]
            pair = labels['conditional'][selected, None]
            weight[pos] = gate * (0.35 if arm == 'unpaired' else np.where(pair, 0.75, 0.35))
            trace = dict(positions=pos.tolist(), **{k: v[selected].tolist() for k, v in labels.items()})
    return torch.tensor(gap, dtype=torch.float32), torch.tensor(weight, dtype=torch.float32), trace


def assign(adv, p, action, gap, weight, scale):
    # Policy-centred first-leg advantage. The second leg keeps its own sampled group advantage.
    residual = gap[..., None] * ((action == 0).float() - p[..., 0, None])
    local = (scale * residual).clamp(-2, 2)
    first = adv + weight[..., None] * (local - adv)
    return torch.stack((first, adv), -1)


def behavior(model, x, spec):
    p, cont = model(x)
    eps = spec.get('explore', 0)
    if not eps:
        return p, cont
    return (1 - eps) * p + eps * 0.5, (1 - eps) * cont + eps * 0.5


def optimize(bank, arm, seed, selected, raw, recorder=None):
    spec = bank.env.spec
    torch.manual_seed(seed)
    model = Scout()
    opt = torch.optim.Adam(model.parameters(), lr=spec['lr'])
    rng = torch.Generator().manual_seed(seed + 11000)
    probe = Verifier(bank.responses, selected) if len(selected) else None
    logs = []
    for step in range(spec['rounds']):
        if spec.get('rescue'):
            ids = sample_indices(bank.env, selected, rng)
        else:
            ids = torch.randperm(bank.env.n, generator=rng)[: spec['minibatch']]
        x = bank.x[ids]
        with torch.no_grad():
            p, cont = behavior(model, x, spec)
            a, r, b, route, success, reward = bank.sample(ids, p, cont, rng)
            old = probability(p, cont, a, r, b)
            gap, w, trace = credit(arm, spec, probe, cont, ids, raw)
            adv = assign(group_advantage(reward), p, a, gap, w, spec['credit_scale'])
            if spec.get('rescue') and probe is not None and arm != 'first_only':
                trace['second'] = correct(adv, probe, ids, cont, a, r, b, spec)
            if recorder is not None:
                recorder(step, ids, p, a, r, b, route, success, reward, w, adv, trace)
            roll = hashlib.sha256(
                torch.cat([a[..., None], r[..., None], b[..., None], route, success[..., None]], -1)
                .byte()
                .numpy()
                .tobytes()
            ).hexdigest()
        for epoch in range(spec['epochs']):
            p, cont = behavior(model, x, spec)
            selected_probs = probability(p, cont, a, r, b)
            ratio = selected_probs / old.clamp_min(1e-10)
            if epoch == 0 and not torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5):
                raise ValueError('On-policy probabilities changed')
            clipped = ratio.clamp(1 - spec['clip'], 1 + spec['clip'])
            gain = torch.minimum(ratio * adv, clipped * adv).mean()
            # Binary entropy of the two decision distributions at visited states.
            q = selected_probs.clamp(1e-6, 1 - 1e-6)
            entropy = -(q * q.log() + (1 - q) * (1 - q).log()).mean()
            loss = -gain - spec['entropy'] * entropy
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        logs.append(
            dict(
                step=step,
                ids=ids.tolist(),
                success=int(success.sum()),
                reward=float(reward.mean()),
                changed=int((w > 0).sum()),
                trajectory=roll,
                loss=loss.item(),
                grad=norm.item(),
                labels=trace,
            )
        )
    return model, logs


def train(root, audit=False, rescue=False):
    env = Mission(root, 'train', rescue=rescue)
    spec = env.spec
    bank = Rollouts(env)
    ranks, raw = rank_rescue(root, env) if rescue else rank(root, env)
    manifest = {
        path: digest(root / path)
        for path in (
            'protocol.json',
            'train-111.json',
            'calib-111.json',
            'calib/scores.json',
            'train/scores.json',
            'train/priorities.json',
        )
    }
    for seed in spec['seeds']:
        for arm in spec['arms']:
            folder = root / str(seed) / arm
            folder.mkdir(parents=True, exist_ok=True)
            ids = select(env, ranks, arm, seed)
            model, logs = optimize(bank, arm, seed, ids, raw)
            path = folder / 'actor.pt'
            data = dict(arm=arm, seed=seed, verified=ids.tolist(), rounds=logs)
            if audit or path.exists():
                if data != read(folder / 'train.json'):
                    raise ValueError(f'Trace mismatch {folder}')
                last = load_scout(path).state_dict()
                if not all(torch.equal(v, last[k]) for k, v in model.state_dict().items()):
                    raise ValueError(f'Weight mismatch {folder}')
            else:
                seal(folder / 'train.json', data)
                save(path, model.state_dict())
            manifest[f'{seed}/{arm}'] = digest(path)
            print(seed, arm, len(ids), sum(r['changed'] for r in logs), logs[-1]['reward'], flush=True)
    if audit and not (root / 'frozen.json').exists():
        raise ValueError('Missing original manifest')
    seal(root / 'frozen.json', manifest)
    if audit:
        print('All training trajectories, credits and final weights reproduced.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--rescue', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.root, args.audit, args.rescue)
