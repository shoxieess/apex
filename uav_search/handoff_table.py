"""Construct fixed-state message swaps and obtain blind Bailian credit on training flights."""

import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from uav_search.action_branch import BranchTeacher, Flight
from uav_search.fleet_memory import CELL_M
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import read, scenario, write_json
from uav_search.grpo_stage8 import protocol
from uav_search.train_fleet import TURNS

ARMS = ('inward', 'outward')


def projected_message(view, frame, origin, label):
    # Directional features of the transmitted semantic voxels only. No target
    # coordinates, source turn, source pose, arm name or outcome enter here.
    features = np.zeros((2, 4), dtype=np.float32)
    if view is None:
        return features
    _, _, _, layer, ids, labels = view
    cells = np.argwhere(ids >= 0)
    if not len(cells):
        return features
    points = origin[:2] + (cells[:, :2] + 0.5) * CELL_M
    bearings = np.arctan2(*(points - frame.position[:2]).T[::-1])
    angles = np.deg2rad(frame.yaw_deg + np.asarray(TURNS))
    alignment = np.cos(bearings[:, None] - angles[None, :])
    conf = layer[tuple(cells.T)][:, 0]
    target = np.array([labels[k].lower() == label.lower() for k in ids[tuple(cells.T)]])
    for i, mask in enumerate((target, ~target)):
        if mask.any():
            features[i] = (alignment[mask] * conf[mask, None]).mean(0)
    return features


def deliver(flight, fork, view, receiver):
    mem = copy.copy(fork.memory)
    mem.views = list(mem.views)
    if view is not None:
        if view[1] == receiver or view[0] != 'source':
            raise ValueError('Invalid sender')
        mem.views.append(view)
    state, ds, _, clues = flight.decide(fork.frames, mem, 12.0, 1)
    features = torch.zeros((2, 8))
    index = flight.names.index(receiver)
    features[index] = torch.tensor(
        projected_message(view, fork.frames[receiver], mem.memory.origin, flight.task.detector_labels[0])
    ).flatten()
    if not ds[receiver].mask.all():
        raise ValueError('Changed action space')
    return torch.cat((state, features), dim=1), [c for c in clues if c['source'] == 'source']


def table(folder, spec):
    data = read(folder / 'flight.json')
    row = data['layout']
    saved = torch.load(folder / 'views.pt', weights_only=False)
    fork = saved['fork']
    task, opts, record = scenario(dict(spec, train=row['seats']), 'train')
    actor = DirectionalGRPO(task, 0, 0.05)
    f = Flight(task, opts, None, actor, record['object_position'])
    f.ep_id = row['id']
    f.sample_seed = row['seed']
    f.greedy = True
    try:
        r = row['receiver']
        raw, _, _, _ = f.decide(fork.frames, fork.memory, 0, 0)
        if not torch.equal(raw, fork.state):
            raise ValueError('Initial inputs differ')
        states = {'start': torch.cat((raw, torch.zeros(2, 8)), dim=1)}
        states['hidden'], _ = deliver(f, fork, None, r)
        clues = {}
        for name in ARMS:
            msg = saved['sources'][name]['view']
            states[name], clues[name] = deliver(f, fork, msg, r)
            for sl in (slice(50, 150), slice(200, 309)):
                if not torch.equal(states[name][:, sl], states['hidden'][:, sl]):
                    raise ValueError('Nonsemantic input changed')
        # Reconstruct both remove/restore paths from the stored observations.
        for name, other in zip(ARMS, ARMS[::-1], strict=True):
            restored = copy.copy(fork)
            mem = restored.memory = copy.copy(fork.memory)
            mem.views = [*fork.memory.views, saved['sources'][name]['view']]
            del mem.views[-1]
            for label in ('hidden', other, name):
                view = None if label == 'hidden' else saved['sources'][label]['view']
                replay, _ = deliver(f, restored, view, r)
                if not torch.equal(replay, states[label]):
                    raise ValueError('Message restoration failed')
        outcomes = [[int(rep[str(a)]['success']) for a in range(4)] for rep in data['outcomes']]
        return {
            'states': states,
            'clues': clues,
            'y': torch.tensor(outcomes, dtype=torch.float32),
            'r': f.names.index(r),
            'layout': row,
            'data': data,
            'goal': task.description,
        }
    finally:
        f.platform.close()


class HandoffTeacher(BranchTeacher):
    question = (
        'Did this individual action contribute evidence to the joint search? The first aircraft scouts '
        'and returns. Its single semantic observation is transmitted to the other aircraft. Judge the '
        'scout on the concrete landmarks it mapped and whether they could guide the response. Judge '
        'the recipient on whether its move exploits that evidence. Prefer spatially consistent actions. '
        'A detection alone can be wrong. Do not assume that the move succeeded.'
    )


def requests(t):
    row, data = t['layout'], t['data']
    requests = []
    for j, name in enumerate(ARMS):
        s = data['sources'][name]
        for a in range(4):
            r = data['outcomes'][0][str(a)]
            timeline = []
            for who, e in [('scout', s), ('recipient', r)]:
                step = {k: e[k] for k in ['uav', 'xyz', 'yaw', 'turn', 'blocked']}
                step.update(id=who, start=row['seats']['AB'.index(e['uav'])][:2])
                if who == 'scout':
                    step.update(view=e['commit'], shared=t['clues'][name][:10])
                else:
                    step.update(detection=e['hit'])
                timeline.append(step)
            for who in ('scout', 'recipient'):
                requests.append(
                    (
                        f'{j}-{a}-{who}',
                        {'goal': t['goal'], 'coordinate_system': 'scene_ned_m', 'timeline': timeline},
                        who,
                    )
                )
    return requests


def score(folder, t, teacher):
    path = folder / 'teacher.json'
    answers = read(path) if path.exists() else {}
    pending = requests(t)
    for attempt in range(4):
        missing = [item for item in pending if item[0] not in answers]
        if not missing:
            return

        def ask(item):
            key, state, who = item
            return key, teacher.score_action(state, who)

        with ThreadPoolExecutor(max_workers=4) as workers:
            for key, (_, value, status, model) in workers.map(ask, missing):
                if status == 'ok':
                    answers[key] = {'score': value, 'model': model or teacher.model}
                    write_json(path.with_suffix('.tmp'), answers)
                    path.with_suffix('.tmp').replace(path)
                else:
                    print(folder, key, status, flush=True)
        if len(answers) == len(pending):
            return
        time.sleep(2**attempt)
    raise RuntimeError('Incomplete teacher scores')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec, rows = protocol(args.root)
    teacher = HandoffTeacher(timeout=40.0)
    try:
        for row in rows:
            if row['phase'] != 'train':
                continue
            folder = args.root / row['id']
            while args.wait and not (folder / 'flight.json').exists():
                time.sleep(5)
            t = table(folder, spec)
            score(folder, t, teacher)
            print(folder, 'complete', t['y'].tolist(), flush=True)
    finally:
        teacher.close()
