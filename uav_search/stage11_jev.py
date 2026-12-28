"""Blind nomination. Always query both possible acquisitions under both histories."""

import argparse
from pathlib import Path

import numpy as np

from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.grpo_stage6 import read
from uav_search.stage9_perception import atomic
from uav_search.stage9_teacher import score, signature
from uav_search.stage10_policy import TURNS
from uav_search.stage11_task import ASSIGNMENTS, Search

QUESTION = (
    'How much new, actionable evidence will this scan add for its recipient, given their current '
    'uncertainty and alternative views? Score expected marginal help for jointly locating BOTH '
    'emergency beacons. Discount unnecessary rechecks and poor measurements. Neither drone can '
    'infer its assigned boat from the other frequency. The scout has one scan and no camera.'
)


def requests(search):
    for i, layout in enumerate(search.layouts[: search.spec['teacher_layouts']]):
        for need in (0, 1):
            obs = layout.prior(ASSIGNMENTS[i % 4], need)
            for j in (0, 1):

                def status(k, obs=obs, layout=layout):
                    return dict(
                        absolute_signal_contrast=round(abs(obs[k]), 3),
                        alternative_routes=len(search.routes[layout.start[k]]),
                        expected_scan_strength=round(layout.radio[k], 3),
                    )

                yield (
                    f'{i}-{need}-{j}',
                    QUESTION,
                    dict(
                        task='Each camera drone chooses one three-leg flight route and has one exposure. '
                        'Contrast near zero is ambiguous. Nearly one is strong evidence for a single zone.',
                        move=dict(turn=TURNS[layout.relays[j]], sense='acquire radio bearing for recipient'),
                        recipient=status(j),
                        other_camera=status(1 - j),
                    ),
                )


def nominate(root, search, online=False):
    folder = root / 'jev'
    folder.mkdir(exist_ok=True)
    items = list(requests(search))
    if online:
        teacher = BailianDecisionTeacher()
        teacher.question = QUESTION
        try:
            score(folder, items, {QUESTION: teacher})
        finally:
            teacher.close()
    rec = read(folder / 'scores.json')
    if rec['signature'] != signature(items) or signature(read(folder / 'questions.json')) != signature(items):
        raise ValueError('Teacher input mismatch')
    values = [rec['scores'][k] for k, _, _ in items]
    if not all(v['model'] == 'decision-model' and 0 <= v['score'] <= 1 for v in values):
        raise ValueError('Invalid teacher output')
    scores = np.array([v['score'] for v in values]).reshape(-1, 2, 2)
    priority = np.abs(scores[:, 0] - scores[:, 1]).mean(1) + 0.25 * scores.max((1, 2))
    chosen = np.argsort(-priority, kind='stable')[: search.spec['shortlist']].tolist()
    return dict(scores=scores.tolist(), chosen=chosen, queries=len(values), priority=priority.tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    results = nominate(args.root, Search(args.root, 'train'), True)
    atomic(args.root / 'nominations.json', results)
    print(results['queries'], results['chosen'])
