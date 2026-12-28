"""Paired on-policy optimization with exact, receiver-conditioned verification of scout actions."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage10 import save
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage11_jev import nominate
from uav_search.stage11_task import ASSIGNMENTS, Search


def mlp(size, output):
    return nn.Sequential(nn.Linear(size, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, output))


class Team(nn.Module):
    def __init__(self):
        super().__init__()
        self.scout = mlp(6, 1)
        self.visibility = mlp(7, 1)
        self.decoder = mlp(2, 2)

    def scan(self, ack):
        return self.scout(ack).squeeze(-1)

    def fly(self, chart, mask, signals):
        # Shared between the two cameras. Neither can see the other one's private signals.
        visual = self.visibility(chart).squeeze(-1)
        weights = self.decoder(signals).softmax(-1)
        logits = 10 * (visual.sigmoid().unsqueeze(1) * weights.unsqueeze(-2)).sum(-1)
        return logits.masked_fill(~mask.unsqueeze(1), -1e8), visual


class Bank:
    """Flat order layout, demand, beacon assignment. Branch axis: probe A, probe B, no delivery."""

    def __init__(self, search):
        self.search = search
        self.cases = [
            search.case(i, ab, n) for i in range(len(search.layouts)) for n in (0, 1) for ab in ASSIGNMENTS
        ]

        def col(k):
            return torch.tensor([r[k] for r in self.cases])

        p = col('start')[:, :2]
        self.ack = col('scout')
        self.signals = torch.stack(
            (col('prior')[:, None, :].expand(-1, 3, -1), col('packet')[:, None, :] * torch.eye(3, 2)), dim=-1
        )
        self.chart = torch.from_numpy(search.charts)[p]
        self.mask = torch.from_numpy(search.mask)[p]
        self.labels = torch.from_numpy(search.truth)[p]
        self.success = self.labels.gather(
            -1, col('targets')[:, :, None, None].expand(-1, -1, search.width, 1)
        ).squeeze(-1)

    def forward(self, model, idx):
        a = model.scan(self.ack[idx])
        b, v = model.fly(self.chart[idx], self.mask[idx], self.signals[idx])
        return a, b, v


def load_model(path):
    model = Team()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def exact(route_logits, hit):
    """Marginalize every pair of routes at the frozen policy. No continuation sampling."""
    expected = (route_logits.double().softmax(-1) * hit[:, None]).sum(-1)
    joint = expected.prod(-1)
    gains = expected[:, :2].diagonal(dim1=1, dim2=2) - expected[:, 2]
    return gains, joint[:, :2] - joint[:, 2:], joint


def paired_credit(gains, net, joint):
    # Average over all four hidden assignments at the same observable scout state.
    g, n, j = [x.reshape(-1, 2, 4, x.shape[-1]).mean(2) for x in (gains, net, joint)]
    diff = j[..., 0] - j[..., 1]
    dg = g[..., 0] - g[..., 1]
    delta = diff[:, 0] - diff[:, 1]
    delta_g = dg[:, 0] - dg[:, 1]
    # A preference requires a recipient improvement and a team improvement from the same action.
    best = (diff < 0).long()[..., None]
    gate = (
        (g.gather(-1, best).squeeze(-1) > 1e-4)
        & (n.gather(-1, best).squeeze(-1) > 1e-4)
        & (diff.abs() > 1e-4)
    )
    interaction = gate.all(1) & (delta * delta_g > 0) & (delta.abs() > 1e-4)
    return (
        diff * gate,
        delta * interaction,
        dict(
            g=g.tolist(),
            n=n.tolist(),
            contrast=diff.tolist(),
            recipient_contrast=dg.tolist(),
            active=gate.tolist(),
            paired=interaction.tolist(),
        ),
    )


def draw(bank, model, idx, size, rng):
    a, b, _ = bank.forward(model, idx)
    branch = torch.multinomial(a.softmax(-1), size, replacement=True, generator=rng)
    row = torch.arange(len(idx))[:, None]
    routes = b[row, branch]
    chosen = torch.multinomial(routes.flatten(0, 2).softmax(-1), 1, generator=rng).reshape(len(idx), size, 2)
    correct = bank.success[idx][row[:, :, None], torch.arange(2), chosen]
    reward = correct.prod(-1)
    advantage = (reward - reward.mean(1, keepdim=True)) / reward.std(
        1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)
    old = log_prob(a, b, branch, chosen)
    return branch, chosen, old, advantage, reward


def log_prob(a, b, branch, chosen):
    scan = a.log_softmax(-1).gather(1, branch)
    route = b.log_softmax(-1)[torch.arange(len(a))[:, None], branch]
    return torch.cat([scan[..., None], route.gather(-1, chosen[..., None]).squeeze(-1)], -1)


def optimize(bank, model, chosen, seed):
    spec = bank.search.spec
    rng = torch.Generator().manual_seed(seed + 1900)
    # Learn visual feasibility from the training survey only, independent of beacon assignment.
    chart = torch.from_numpy(bank.search.charts)
    mask = torch.from_numpy(bank.search.mask)
    y = torch.from_numpy(bank.search.truth)
    opt = torch.optim.Adam(model.visibility.parameters(), lr=0.009)
    for _ in range(300):
        visibility = model.visibility(chart[mask]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(visibility, y[mask])
        opt.zero_grad()
        loss.backward()
        opt.step()
    opt = torch.optim.Adam(
        [
            {'params': model.visibility.parameters(), 'lr': 0.0005},
            {'params': model.decoder.parameters()},
            {'params': model.scout.parameters()},
        ],
        lr=spec['lr'],
    )
    verified = (torch.tensor(chosen)[:, None] * 8 + torch.arange(8)).flatten()
    logs = []
    for step in range(spec['rounds']):
        idx = torch.randperm(len(bank.cases), generator=rng)[: spec['groups']]
        with torch.no_grad():
            branch, route, old, adv, rewards = draw(bank, model, idx, spec['group_size'], rng)
            _, probes, _ = bank.forward(model, verified)
            preference, interaction, trace = paired_credit(*exact(probes, bank.success[verified]))
        for epoch in range(spec['epochs']):
            a, b, v = bank.forward(model, idx)
            ratio = (log_prob(a, b, branch, route) - old).exp()
            if epoch == 0 and not torch.allclose(ratio, torch.ones_like(ratio), atol=1e-5):
                raise ValueError('Old policy mismatch')
            grpo = -torch.minimum(ratio * adv[..., None], ratio.clamp(0.8, 1.2) * adv[..., None]).mean()
            scores = model.scan(bank.ack[verified]).reshape(-1, 2, 4, 2).mean(2)
            gaps = scores[..., 0] - scores[..., 1]
            provider = (preference.abs() * F.softplus(-preference.sign() * gaps)).mean()
            conditional = (
                interaction.abs() * F.softplus(-interaction.sign() * (gaps[:, 0] - gaps[:, 1]))
            ).mean()
            # Exact expected receiver reward across both transmissions and silence.
            receiver = -(b.softmax(-1) * bank.success[idx, None]).sum(-1).mean()
            grounding = F.binary_cross_entropy_with_logits(
                v[bank.mask[idx]], bank.labels[idx][bank.mask[idx]]
            )
            total = grpo + 0.5 * receiver + 0.1 * grounding + 0.4 * provider + 0.2 * conditional
            opt.zero_grad()
            total.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        logs.append(
            dict(
                step=step,
                success=int(rewards.sum()),
                reward=rewards.mean().item(),
                grpo=grpo.item(),
                conditional=conditional.item(),
                provider=provider.item(),
                receiver=receiver.item(),
                visual=grounding.item(),
                norm=norm.item(),
                paired=int(interaction.count_nonzero()),
                verified=trace,
                idx=idx.tolist(),
                scans=branch.tolist(),
                routes=route.tolist(),
            )
        )
    return logs


def train(root, audit=False):
    bank = Bank(Search(root, 'train'))
    spec = bank.search.spec
    ranking = nominate(root, bank.search)
    if ranking != read(root / 'nominations.json'):
        raise ValueError('Ranking mismatch')
    manifest = {
        key: digest(root / key)
        for key in ['protocol.json', 'train_layouts.json', 'nominations.json', 'jev/scores.json']
    }
    for seed in spec['model_seeds']:
        torch.manual_seed(seed)
        model = Team()
        folder = root / str(seed)
        folder.mkdir(exist_ok=True)
        logs = optimize(bank, model, ranking['chosen'], seed)
        actor = folder / 'actor.pt'
        if audit or actor.exists():
            if read(folder / 'updates.json') != logs:
                raise ValueError('Training replay mismatch')
            frozen = load_model(actor).state_dict()
            if not all(torch.equal(t, frozen[k]) for k, t in model.state_dict().items()):
                raise ValueError('Weight mismatch')
        else:
            atomic(folder / 'updates.json', logs)
            save(actor, model.state_dict())
        manifest[str(seed)] = digest(actor)
        print(
            seed,
            'episodes',
            sum(len(r['scans']) * spec['group_size'] for r in logs),
            'final batch',
            logs[-1]['reward'],
            'paired',
            logs[-1]['paired'],
            flush=True,
        )
    if audit or (root / 'frozen.json').exists():
        if read(root / 'frozen.json') != manifest:
            raise ValueError('Manifest mismatch')
        print('All updates and weights reproduced')
    else:
        atomic(root / 'frozen.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.root, args.audit)
