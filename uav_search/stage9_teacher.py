"""Blind candidate ratings. The only per-layout input is its semantic maps, never outcome files."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.fleet_memory import CELL_M
from uav_search.grpo_stage6 import read, scenario
from uav_search.grpo_stage9 import protocol
from uav_search.stage9_perception import atomic
from uav_search.train_fleet import TURNS

HISTORIES = ('none', 'prior', 'sham')
HELP = (
    'Will this scout move provide a meaningful extra chance for the teammate to correctly '
    'localize the requested target on its next move? Judge the marginal help of sending the new '
    'map versus withholding it given what the teammate already knows. Reward resolving ambiguity '
    'and actionable new evidence. Discount redundant sightings, distant distractors, conflicting '
    'directions, or context that does not help choose a direction. The scout cannot finish the task.'
)
GENERIC = 'Did this scouting move make concrete progress toward finding the requested target?'


def packet(view, origin, frame):
    _, _, _, layer, ids, labels = view
    angle = np.deg2rad(frame.yaw_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = np.argwhere(ids >= 0)
    keys = ids[tuple(points.T)]
    xy = (origin[:2] + (points[:, :2] + 0.5) * CELL_M - frame.position[:2]) @ rotation
    weights = layer[tuple(points.T)][:, 0]
    result = []
    for i in np.unique(keys):
        cond = keys == i
        pos = xy[cond]
        result.append(
            dict(
                category=labels[i],
                cells=int(cond.sum()),
                relevance=round(float(weights[cond].max()), 4),
                centre_m=np.round(pos.mean(0), 2).tolist(),
                spread_m=round(float(np.linalg.norm(pos.std(0))), 2),
            )
        )
    return result


def queries(saved, row, goal):
    mem = saved['memory']
    r = row['receiver']
    receiver = saved['frames'][r]

    def info(view):
        return packet(view, mem.memory.origin, receiver)

    own = info(mem.views[0])
    for a in range(4):
        msg = info(saved[f'm{a}'])
        for h in (*HISTORIES, 'generic'):
            state = dict(
                target=goal,
                axes='[forward,right] meters from receiver. Four 4m options: straight, left, right, back. Relevance is a category prior, not verified identity.',
                receiver_local_map=own,
                earlier_shared_map=info(saved[h]) if h in ('prior', 'sham') else [],
                move=dict(scout_turn_degrees=TURNS[a], new_semantic_cells=msg),
            )
            yield f'{a}-{h}', (GENERIC if h == 'generic' else HELP), state


def signature(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def score(folder, items, teachers):
    path = folder / 'scores.json'
    key = signature(items)
    if path.exists():
        record = read(path)
        if record['signature'] != key:
            raise ValueError('Scoring input changed')
    else:
        record = dict(signature=key, scores={})
    atomic(folder / 'questions.json', items)

    def request(item):
        name, question, state = item
        for attempt in range(4):
            _, value, status, model = teachers[question].score_action(state, 'move')
            if status == 'ok' and model == 'decision-model':
                return name, dict(score=value, model=model)
            time.sleep(2**attempt)
        raise RuntimeError(f'Teacher failed for {name}: {status}')

    with ThreadPoolExecutor(4) as pool:
        pending = [item for item in items if item[0] not in record['scores']]
        for name, result in pool.map(request, pending):
            record['scores'][name] = result
            atomic(path, record)
    print(folder, len(record['scores']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    plan = protocol(args.root)
    teachers = {q: BailianDecisionTeacher() for q in (HELP, GENERIC)}
    for q, t in teachers.items():
        t.question = q
    try:
        goal = scenario(plan['spec'], 'train')[0].description
        for row in plan['layouts']:
            folder = args.root / row['id']
            start = time.monotonic()
            while args.wait and not (folder / 'maps.pt').exists() and time.monotonic() - start < 360:
                time.sleep(2)
            if (folder / 'maps.pt').exists():
                saved = torch.load(folder / 'maps.pt', weights_only=False)
                score(folder, list(queries(saved, row, goal)), teachers)
    finally:
        for t in teachers.values():
            t.close()
