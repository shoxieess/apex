"""Recompute message interventions, all response utilities and diagnostic checks, offline."""

import argparse
import copy
import csv
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from uav_search import config
from uav_search.action_branch import Flight, fingerprint
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import read, scenario
from uav_search.grpo_stage8 import location
from uav_search.grpo_stage9 import local_spec, poses, protocol
from uav_search.handoff_table import deliver
from uav_search.mediation_grpo import digest, load_frozen
from uav_search.stage9_perception import atomic
from uav_search.stage9_teacher import HISTORIES, queries, signature
from uav_search.train_fleet import TURNS


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def dump(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def audit_camera(folder, saved, row, task, options, ref):
    frames = torch.load(folder / 'frames.pt', weights_only=False)
    labels = read(folder / 'labels.json')
    cameras = read(folder / 'camera.json')
    require(len(frames) == len(cameras) == len(labels) == 15, folder)
    require(saved['frame_hash'] == digest(folder / 'frames.pt'), folder)
    for key, entry in frames.items():
        targets = poses(row, key, task.cruise_z, options.step_m)
        for n, frame in entry.items() if key == 'base' else [(entry.uav_id, entry)]:
            rec = cameras[key][n]
            require(
                not rec['reused']
                and rec['fresh_digest'] == rec['input_digest'] == hashlib.sha256(frame.png).hexdigest(),
                folder,
            )
            expected, yaw = targets[n]
            require(
                np.allclose(expected, frame.position)
                and frame.yaw_deg == yaw
                and max(rec['camera_m'], rec['body_m']) <= 0.15
                and rec['angle_deg'] <= 1.5,
                folder,
            )
            require(task.aircraft['AB'.index(n)].contains(expected, margin=1.5), folder)
            if key == 'base':
                require(saved['frames'][n].png == frame.png, folder)
                if n == row['sender']:
                    continue
            else:
                require(n == (row['receiver'] if key[0] in 'yz' else row['sender']), folder)
            label = labels['own' if key == 'base' else key]
            require(label == location(label['hit'], ref), folder)
            if key[0] not in 'yz':
                view = saved['memory'].views[0] if key == 'base' else saved[key]
                require(view[1] == n and view[2] == frame.key, folder)
    return labels, dict(
        camera_max=max(v['camera_m'] for pair in cameras.values() for v in pair.values()),
        angle_max=max(v['angle_deg'] for pair in cameras.values() for v in pair.values()),
        identical_images=sum(
            cameras[f'y{i}'][row['receiver']]['fresh_digest']
            == cameras[f'z{i}'][row['receiver']]['fresh_digest']
            for i in range(4)
        ),
    )


def credits(values):
    # Shape: histories x (no message, four choices) x sweeps.
    messages = values[:, 1:, :]
    return messages - values[:, :1, :], messages - (messages.sum(axis=1, keepdims=True) - messages) / 3


def summary_evidence(items):
    boats = [c for c in items if c['category'].lower() == 'boat']

    def geom(c):
        dx, dy = c['centre_m']
        distance = math.hypot(dx, dy)
        align = max(abs(dx), abs(dy)) / max(distance, 0.1)
        return c['relevance'] * align * math.exp(-abs(distance - 16) / 8)

    return dict(
        cells=sum(c['cells'] for c in items),
        boat_cells=sum(c['cells'] for c in boats),
        confidence=max([0] + [c['relevance'] for c in boats]),
        geometry=max([0] + [geom(c) for c in boats]),
    )


@torch.no_grad()
def response_states(flight, saved, row, actors):
    r = row['receiver']
    index = flight.names.index(r)
    states = []
    for h in HISTORIES:
        memory = copy.copy(saved['memory'])
        memory.views = list(memory.views)
        if h != 'none':
            memory.views.append(saved[h])
        fork = SimpleNamespace(memory=memory, frames=saved['frames'])
        entries = []
        for key in [None, 'm0', 'm1', 'm2', 'm3']:
            msg = None if key is None else saved[key]
            state, _ = deliver(flight, fork, msg, r)
            if states:
                for sl in [slice(50, 150), slice(200, 309)]:
                    require(torch.equal(state[:, sl], states[0][0][:, sl]), 'Nonsemantic change')
                require(torch.equal(state[:, 313:], states[0][len(entries)][:, 313:]), 'Message changed')
            entries.append(state)
        states.append(entries)
    # Recompute the original policy independently per intervention and per seed.
    probs = np.array(
        [[[a(state)[index].softmax(-1).tolist() for state in entries] for entries in states] for a in actors]
    )
    require(np.allclose(probs.sum(-1), 1), 'Distribution')
    return probs, [[fingerprint(state) for state in entries] for entries in states]


def changes(g, d, margin):
    return np.all((g >= margin) & (d >= margin), axis=-1)


def analyze(folder, row, plan, actors):
    task, opts, record = scenario(local_spec(plan['spec'], row), 'train')
    saved = torch.load(folder / 'maps.pt', weights_only=False)
    items = list(queries(saved, row, task.description))
    named = {k: data for k, _, data in items}
    teacher = read(folder / 'scores.json')
    require(teacher['signature'] == signature(items) == signature(read(folder / 'questions.json')), folder)
    require(set(named) == set(teacher['scores']), folder)
    scores = {
        k: v['score']
        for k, v in teacher['scores'].items()
        if v['model'] == 'decision-model' and 0 <= v['score'] <= 1
    }
    require(len(scores) == 16, folder)
    flight = Flight(task, opts, None, DirectionalGRPO(task, 0, 0.05), record['object_position'])
    flight.ep_id = row['id']
    flight.sample_seed = plan['settings']['seed']
    flight.greedy = True
    try:
        probs, hashes = response_states(flight, saved, row, actors)
    finally:
        flight.platform.close()
    labels, info = audit_camera(folder, saved, row, task, opts, record['object_position'])
    y = np.array([[int(labels[f'{k}{a}']['success']) for k in 'yz'] for a in range(4)])
    p = probs.mean(0)
    values = p @ y
    g, d = credits(values)
    margin = plan['settings']['margin']
    hits = changes(g, d, margin)
    history = summary_evidence(named['0-prior']['earlier_shared_map'])
    sham = summary_evidence(named['0-sham']['earlier_shared_map'])
    own = summary_evidence(named['0-none']['receiver_local_map'])
    yaw = row['seats']['AB'.index(row['receiver'])][2]
    fixed = 0 if row['receiver'] == 'A' else 270
    heading = max(range(4), key=lambda a: math.cos(math.radians(yaw + TURNS[a] - fixed)))
    layout = dict(
        layout=row['id'],
        receiver=row['receiver'],
        quadrant=row['quadrant'],
        prior_boat=history['boat_cells'],
        sham_boat=sham['boat_cells'],
        own_boat=own['boat_cells'],
        prior_changed=hashes[0][0] != hashes[1][0],
        sham_changed=hashes[0][0] != hashes[2][0],
        first=''.join(map(str, y[:, 0])),
        repeat=''.join(map(str, y[:, 1])),
        oracle=float(y.max(0).mean()),
        heading=float(y[heading].mean()),
        hidden=float(values[0, 0].mean()),
        history=float(values[1, 0].mean()),
        control=float(values[2, 0].mean()),
        **info,
    )
    candidates = []
    for a in range(4):
        packet = named[f'{a}-none']['move']['new_semantic_cells']
        scope = dict(
            layout=row['id'],
            receiver=row['receiver'],
            action=a,
            turn=TURNS[a],
            **summary_evidence(packet),
            sender_hit=bool(labels[f'm{a}']['hit']),
            own_hit=bool(labels['own']['hit']),
            history_hit=bool(labels['prior']['hit']),
            generic=scores[f'{a}-generic'],
        )
        for j, h in enumerate(HISTORIES):
            delta = probs[:, j, a + 1] - probs[:, j, 0]
            hidden = y[probs[:, j, 0].argmax(-1)]
            shown = y[probs[:, j, a + 1].argmax(-1)]
            # A seed must switch from failure to success on BOTH sets of labels.
            rescued = ((shown - hidden) == 1).all(axis=1)
            damaged = ((hidden - shown) == 1).all(axis=1)
            scope.update(
                {
                    h + '_rescued': int(rescued.sum()),
                    h + '_damaged': int(damaged.sum()),
                    h + '_score': scores[f'{a}-{h}'],
                    h + '_tv': float(np.abs(delta).sum(-1).mean() / 2),
                    h + '_flip': float((probs[:, j, a + 1].argmax(-1) != probs[:, j, 0].argmax(-1)).mean()),
                    h + '_verified': bool(hits[j, a]),
                    h + '_harm': bool((g[j, a] <= -margin).all()),
                    h + '_value': float(values[j, a + 1].mean()),
                    h + '_g': float(g[j, a].mean()),
                    h + '_d': float(d[j, a].mean()),
                }
            )
            for k in range(2):
                scope[f'{h}_g{k}'] = float(g[j, a, k])
                scope[f'{h}_d{k}'] = float(d[j, a, k])
        scope.update(
            score_gap=scope['none_score'] - scope['prior_score'],
            g_gap=scope['none_g'] - scope['prior_g'],
            d_gap=scope['none_d'] - scope['prior_d'],
            placebo=scope['none_d'] - scope['sham_d'],
            verified_drop=bool(((d[0, a] - d[1, a]) >= margin).all() and hits[0, a]),
        )
        candidates.append(scope)
    details = dict(
        response_probs=probs.tolist(),
        outcomes=y.tolist(),
        states=hashes,
        hashes={
            name: digest(folder / name)
            for name in [
                'frames.pt',
                'camera.json',
                'maps.pt',
                'labels.json',
                'questions.json',
                'scores.json',
                'descriptions.json',
            ]
        },
    )
    return layout, candidates, details


def audit(root, partial=False):
    plan = protocol(root)
    actors = [
        load_frozen(config.ROOT / plan['settings']['previous'], plan['spec'], seed)
        for seed in plan['spec']['seeds']
    ]
    rows, actions, details = [], [], {}
    for row in plan['layouts']:
        folder = root / row['id']
        if partial and (
            not (folder / 'scores.json').exists() or len(read(folder / 'scores.json')['scores']) < 16
        ):
            continue
        layout, candidates, data = analyze(folder, row, plan, actors)
        rows.append(layout)
        actions.extend(candidates)
        details[row['id']] = data
    if not partial:
        dump(root / 'layouts.csv', rows)
        dump(root / 'candidates.csv', actions)
        atomic(root / 'replay.json', details)
    return rows, actions, details


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows, actions, _ = audit(args.root)
    print(len(rows), 'layouts', len(actions), 'actions')
