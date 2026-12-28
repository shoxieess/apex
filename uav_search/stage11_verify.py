"""Check nominations against the enumerated training branches and validate retained AirSim flight records."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage11 import Bank, exact, load_model
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage11_jev import nominate
from uav_search.stage11_task import Search, score_hit


@torch.no_grad()
def teacher_audit(root):
    s = Search(root, 'train')
    ranking = nominate(root, s)
    bank = Bank(s)
    scores = np.array(ranking['scores'])
    idx = torch.arange(len(scores) * 8)
    gaps = []
    for seed in s.spec['model_seeds']:
        model = load_model(root / str(seed) / 'actor.pt')
        _, route, _ = bank.forward(model, idx)
        _, _, joint = exact(route, bank.success[idx])
        gaps.append((joint[:, 0] - joint[:, 1]).reshape(-1, 2, 4).mean(-1).numpy())
    g = np.mean(gaps, 0)
    diff = scores[..., 0] - scores[..., 1]
    out = {}
    for label, indices in [('all', np.arange(len(scores))), ('nominated', ranking['chosen'])]:
        d = diff[indices]
        gap = g[indices]
        out[label] = dict(
            decisions=int(d.size),
            favor_weaker=int((d * [1, -1] > 0).sum()),
            decisive=int((abs(gap) > 0.01).sum()),
            same_direction=int(((d * gap > 0) & (abs(gap) > 0.01)).sum()),
            means=scores[indices].mean(0).tolist(),
        )
    return out


def check_live(root):
    s = Search(root, 'test')
    seed = str(s.spec['model_seeds'][0])
    answers = {}
    model = load_model(root / seed / 'actor.pt')
    with (root / 'evaluation.csv').open() as f:
        rows = {
            (int(x['layout']), int(x['need']), int(x['a_target']), int(x['b_target'])): x
            for x in csv.DictReader(f)
            if x['seed'] == seed
        }
    for path in sorted(root.glob('live*/**/flight-*.json')):
        record = read(path)
        need = record['need']
        targets = record['targets']
        index = record.get('layout', 0)
        factual = rows[(index, need, *targets)]
        forced = record.get('forced', False)
        j = int(factual['recipient']) ^ int(forced)
        layout = s.layouts[index]
        if (
            record['recipient'] != j
            or record['scan'] != layout.relays[j]
            or record['start'] != list(layout.start)
        ):
            raise ValueError('Scout action mismatch')
        if record['delivered'][1 - j] != 0 or record['delivered'][j] != layout.packet(targets, j):
            raise ValueError('Bad sensor delivery')
        if record['prior'] != list(layout.prior(targets, need)):
            raise ValueError('History mismatch')
        p = list(layout.start[:2])
        signal = torch.tensor(list(zip(record['prior'], record['delivered'], strict=True)))[None, None]
        with torch.no_grad():
            logits, _ = model.fly(
                torch.from_numpy(s.charts[p])[None], torch.from_numpy(s.mask[p])[None], signal
            )
        selected = logits[0, 0].argmax(-1).tolist()
        if selected != record['selected'] or any(
            list(s.routes[v][a][1]) != route
            for v, a, route in zip(p, selected, record['routes'], strict=True)
        ):
            raise ValueError('Cannot reproduce committed routes')
        holder = record['steps']
        frames = 0
        for t, event in enumerate(holder):
            acts = [None, None, record['scan']] if t == 0 else [r[t - 1] for r in record['routes']] + [None]
            if event['actions'] != acts:
                raise ValueError('Unexpected control command')
            for name, check in event.get('sensors', {}).items():
                image = path.parent / f'{need}-{t}-{name}.png'
                if check['reused'] or digest(image) != check['fresh_digest']:
                    raise ValueError('Frame digest mismatch')
                frames += 1
        safety = record['result'] == 'safety'
        if not safety:
            if frames != 12 or len(holder) != 4:
                raise ValueError('Incomplete flight')
            correct = [score_hit(h, k, s.spec) for h, k in zip(record['hits'], targets, strict=True)]
            if correct != record['correct'] or all(correct) != (record['result'] == 'success'):
                raise ValueError('Localization mismatch')
        answers[str(path.relative_to(root))] = dict(
            frames=frames,
            result=record['result'],
            correct=record.get('correct'),
            expected=float(factual['alternative' if forced else 'success']),
            max_drift=max(max(e.get('waypoint_error_m', {'none': 0.0}).values()) for e in holder),
        )
    return answers


def verify(root):
    with (root / 'evaluation.csv').open() as f:
        rows = list(csv.DictReader(f))
    details = {}
    for group, same in [('different_boats', False), ('same_boat', True)]:
        part = [r for r in rows if (r['a_target'] == r['b_target']) == same]
        details[group] = dict(
            cases=len(part),
            paired_reversals=sum(x['strict_reversal'] == 'True' for x in part) // 2,
            **{
                key: float(np.mean([float(r[key]) for r in part]))
                for key in ('success', 'silent', 'delta', 'blind', 'feasible')
            },
        )
    result = dict(teacher=teacher_audit(root), flights=check_live(root), groups=details)
    atomic(root / 'validation.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(1)
    verify(parser.parse_args().root)
