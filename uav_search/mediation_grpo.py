"""Group-relative, clipped policy training with enumerated physical counterfactual outcomes."""

import argparse
import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from uav_search import config
from uav_search.action_branch import fingerprint
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import read, scenario, write_json
from uav_search.grpo_stage8 import protocol
from uav_search.handoff_rescue import restore_view
from uav_search.handoff_table import ARMS, HandoffTeacher, deliver, table


class HandoffActor(DirectionalGRPO):
    """Retain the previous policy. Learn two scalar weights on new semantic evidence."""

    def __init__(self, task, seed):
        super().__init__(task, seed, 0.02)
        self.optimizer.param_groups[0]['lr'] = 0.0003
        self.message = nn.Parameter(torch.zeros(2))
        self.optimizer.add_param_group({'params': [self.message], 'lr': 0.05})

    def forward(self, state):
        base = super().forward(state[:, :313])
        return base + (state[:, 313:].reshape(-1, 2, 4) * self.message[None, :, None]).sum(1)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_parent(spec, seed):
    path = config.ROOT / spec['continuation'] / str(seed) / 'actor.pt'
    actor = HandoffActor(scenario(spec, 'train')[0], seed)
    actor.load_state_dict(dict(torch.load(path, weights_only=True), message=torch.zeros(2)))
    return actor, digest(path)


def load_frozen(root, spec, seed):
    path = root / str(seed) / 'actor.pt'
    saved = read(root / 'frozen.json')
    if (
        digest(path) != saved['policies'][str(seed)]['actor']
        or digest(root / 'protocol.json') != saved['protocol']
    ):
        raise ValueError('Frozen run mismatch')
    actor = HandoffActor(scenario(spec, 'train')[0], seed)
    actor.load_state_dict(torch.load(path, weights_only=True))
    return actor.eval()


@torch.no_grad()
def live_decisions(root, spec, row, flight, fork, sources):
    index = int(row['id'].split('-')[-1])
    seed = spec['seeds'][index % len(spec['seeds'])]
    actor = load_frozen(root, spec, seed)
    receiver = row['receiver']
    i = flight.names.index(receiver)
    memories = {}
    for arm in ARMS:
        mem = copy.copy(fork.memory)
        mem.views = [*mem.views, sources[arm]['view']]
        memories[arm] = mem
    rescued = restore_view(memories['outward'], memories['inward'], 'source')
    choices = {}
    for arm, view in [
        ('inward', memories['inward'].views[-1]),
        ('outward', memories['outward'].views[-1]),
        ('hidden', None),
        ('rescue', rescued.views[-1]),
    ]:
        state, _ = deliver(flight, fork, view, receiver)
        p = actor(state)[i].softmax(-1)
        choices[arm] = {'action': int(p.argmax()), 'p': p.tolist(), 'state': fingerprint(state)}
    if choices['rescue'] != choices['inward']:
        raise ValueError('Incorrect layer transplant')
    order = np.random.default_rng(row['seed'] + 777).permutation(list(choices)).tolist()
    return {'seed': seed, 'choices': choices, 'order': order}


def distributions(actor, t):
    r = t['r']
    labels = t['layout']['source']
    # The model sees only the pre-action state. Index by executed action AFTER inference.
    start = actor(t['states']['start'])[1 - r]
    ps = start[[labels[k] for k in ARMS]].softmax(-1)
    pr = torch.stack([actor(t['states'][k])[r].softmax(-1) for k in ARMS])
    return ps, pr


def advantage(ps, pr, y, scores):
    # Integrate over the full 2 x 4 action space. Each layout is one group.
    value = pr @ y
    team = ps @ value
    sd = torch.sqrt(team * (1 - team)).clamp_min(0.15)
    source = value - value.flip(0)
    response = y - (y.sum() - y) / 3
    delta = pr - pr.flip(0)
    # Exact mediated success contrast under the frozen old response policy.
    # Positive joint bonus requires individually beneficial actions, map use
    # and a receiver success, with no preference for either experimental arm.
    shared = source[:, None].clamp_min(0) * delta.clamp_min(0) * response[None, :].clamp_min(0)
    shared = shared * torch.minimum(scores[:, :, 0], scores[:, :, 1])
    a = (y - team) / sd
    scout = a[None, :] + 0.5 * (source[:, None] * scores[:, :, 0] + shared)
    recipient = a[None, :] + 0.5 * (response[None, :] * scores[:, :, 1] + shared)
    return (
        scout,
        recipient,
        {
            'source': source.tolist(),
            'response': response.tolist(),
            'shared': shared.tolist(),
            'expected': float(team),
        },
    )


def objective(actor, t, old):
    p, q = distributions(actor, t)
    ps, pr, a, b = old
    weight = ps[:, None] * pr

    def clipped(ratio, adv):
        return torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)

    return -(weight * (clipped((p / ps)[:, None], a) + clipped(q / pr, b))).sum() / 2


def train(actor, groups, rounds=24):
    history = []
    for i in range(rounds):
        old = []
        credit = []
        with torch.no_grad():
            for t in groups:
                ps, pr = distributions(actor, t)
                a, b, row = advantage(ps, pr, t['y'][0], t['teacher'])
                old.append((ps, pr, a, b))
                credit.append(dict(layout=t['layout']['id'], **row))
        for _ in range(3):
            loss = torch.stack(
                [objective(actor, t, stats) for t, stats in zip(groups, old, strict=True)]
            ).mean()
            actor.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            actor.optimizer.step()
        history.append(
            {
                'round': i,
                'credit': credit,
                'loss': loss.item(),
                'message': actor.message.tolist(),
                'gain': actor.gain.item(),
            }
        )
    return history


def run(root, audit=False):
    spec, rows = protocol(root)
    groups = []
    hashes = {}
    for row in rows:
        if row['phase'] != 'train':
            continue
        folder = root / row['id']
        t = table(folder, spec)
        scores = read(folder / 'teacher.json')
        if len(scores) != 16 or any(
            v['model'] != 'decision-model' or not 0 <= v['score'] <= 1 for v in scores.values()
        ):
            raise ValueError('Missing Bailian feedback')
        t['teacher'] = torch.tensor(
            [
                [[scores[f'{i}-{j}-{k}']['score'] for k in ('scout', 'recipient')] for j in range(4)]
                for i in range(2)
            ]
        )
        groups.append(t)
        hashes[row['id']] = {f: digest(folder / f) for f in ['flight.json', 'views.pt', 'teacher.json']}
    manifest = {
        'protocol': digest(root / 'protocol.json'),
        'training': hashes,
        'teacher': HandoffTeacher.question,
        'policies': {},
    }
    if (root / 'frozen.json').exists() and not audit:
        raise ValueError('Already frozen')
    for seed in spec['seeds']:
        actor, parent = load_parent(spec, seed)
        history = train(actor, groups)
        folder = root / str(seed)
        folder.mkdir(exist_ok=True)
        path = folder / 'actor.pt'
        if audit:
            weights = torch.load(path, weights_only=True)
            if history != read(folder / 'updates.json') or not all(
                torch.equal(weights[k], v) for k, v in actor.state_dict().items()
            ):
                raise ValueError('Non-reproducible training')
        else:
            torch.save(actor.state_dict(), path)
            write_json(folder / 'updates.json', history)
        manifest['policies'][str(seed)] = {'parent': parent, 'actor': digest(path), 'rounds': len(history)}
        print(seed, 'message', history[-1]['message'], 'gain', history[-1]['gain'], flush=True)
    if audit:
        if read(root / 'frozen.json') != manifest:
            raise ValueError('Training hashes differ')
    else:
        write_json(root / 'frozen.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--audit', action='store_true')
    torch.set_num_threads(2)
    args = parser.parse_args()
    run(args.root, args.audit)
