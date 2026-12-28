"""Offline paired preference update from replicated AirSim forks. Keep the original GRPO run intact."""

import argparse
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from uav_search.apex_branch_map import ApexInference
from uav_search.branch_audit import consistency, suffix
from uav_search.grpo_stage6 import (
    collect,
    initial_actor,
    load_episode,
    read,
    write_json,
)


def matching_controls(first, second):
    def path(ep):
        return [(e['tick'], a['id'], a['action'], a['blocked']) for e in ep.timeline for a in e['actions']]

    if path(first) != path(second):
        return False
    a, b = first.result['confirmation'], second.result['confirmation']
    if a is None or b is None:
        return a is b
    return a['uav'] == b['uav'] and math.dist(a['point_ned'], b['point_ned']) <= 2.0


def preference(folder):
    """Verify consistency between restored controls independently of the online GRPO gate."""
    ep = load_episode(folder)
    trial = ep.result['trial']
    if not trial:
        return None
    row = consistency(folder, ep)
    if row is None:
        raise ValueError(f'Missing replication in {folder}')
    if not row['signed']:
        return None
    replay = suffix(folder, 'replay')
    other = read(folder / 'repeat' / 'result.json')['replay']
    if not matching_controls(replay, type(ep)([], other['timeline'], 0.0, other['metrics'])):
        return None
    step = ep.steps[trial['tick']]
    index = list(step.decisions).index(trial['uav'])
    decision = step.decisions[trial['uav']]
    masked = torch.load(folder / 'alternate_input.pt', weights_only=True).get(trial['key'])
    scores = read(folder / 'scores.json')
    return {
        'state': step.state,
        'mask': torch.as_tensor(decision.mask),
        'index': index,
        'removed': masked,
        'source_score': scores.get(trial['source'], 0.0),
        'source': trial['source'],
        'key': trial['key'],
        'original': trial['original'],
        'alternative': trial['alternative'],
        'weight': row['signed'] * trial['score'],
    }


def log_probs(actor, item):
    def at(state):
        return actor(state)[item['index']].masked_fill(~item['mask'], -torch.inf).log_softmax(-1)

    return at(item['state']), at(item['removed']) if item['removed'] is not None else None


def loss(actor, item):
    full, removed = log_probs(actor, item)
    i, j = item['original'], item['alternative']
    direction = math.copysign(1.0, item['weight'])
    term = F.softplus(-direction * (full[i] - full[j]))
    if removed is not None:
        # Learn to change the response to the map. No intervention on the sender was performed.
        term = term + item['source_score'] * F.softplus(-direction * (full[i] - removed[i]))
    return abs(item['weight']) * term


@torch.no_grad()
def measure(actor, item):
    full, removed = log_probs(actor, item)
    i, j = item['original'], item['alternative']
    return {
        'original': float(full[i].exp()),
        'alternative': float(full[j].exp()),
        'response_delta': float(full[i].exp() - removed[i].exp()) if removed is not None else None,
    }


def train(root, seed, spec):
    base = root / str(seed)
    actor = initial_actor(spec, seed)
    actor.load_state_dict(torch.load(base / 'actor.pt', weights_only=True))
    items = [
        item for folder in sorted(base.glob('group-*/g*-e*')) if (item := preference(folder)) is not None
    ]
    if not items:
        return actor, []
    rows = [
        {
            'action': x['key'],
            'peer_source': x['source'],
            'signed_weight': x['weight'],
            'before': measure(actor, x),
        }
        for x in items
    ]
    for _ in range(3):
        actor.optimizer.zero_grad()
        objective = spec['dependency_weight'] * torch.stack([loss(actor, item) for item in items]).mean()
        objective.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        actor.optimizer.step()
    for row, x in zip(rows, items, strict=True):
        row['after'] = measure(actor, x)
    return actor, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(2)
    spec = read(root / 'manifest.json')['spec']
    detector = None
    for seed in spec['seeds']:
        actor, rows = train(root, seed, spec)
        if not rows:
            continue
        print(seed, rows, flush=True)
        dest = root / str(seed) / 'feedback'
        dest.mkdir(exist_ok=True)
        path = dest / 'actor.pt'
        if path.exists() or args.audit_only:
            saved = torch.load(path, weights_only=True)
            if not all(torch.equal(p, saved[k]) for k, p in actor.state_dict().items()):
                raise ValueError('Feedback checkpoint mismatch')
        else:
            torch.save(actor.state_dict(), path)
            write_json(dest / 'credit.json', rows)
        actor.eval()
        for i, layout in enumerate(spec['held_out']):
            folder = dest / 'eval' / layout
            if args.audit_only:
                ep = load_episode(folder)
            else:
                if detector is None:
                    detector = ApexInference()
                ep = collect(detector, actor, spec, folder, 940000 + i, 0, layout=layout)
            for step in ep.steps:
                logits = actor(step.state)
                for index, d in enumerate(step.decisions.values()):
                    if (
                        int(logits[index].masked_fill(~torch.as_tensor(d.mask), -torch.inf).argmax())
                        != d.action
                    ):
                        raise ValueError('Updated policy replay mismatch')


if __name__ == '__main__':
    main()
