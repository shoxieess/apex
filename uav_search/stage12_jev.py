"""Cache two blind judgments of each first action under matched histories."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.grpo_stage6 import read
from uav_search.stage9_perception import atomic
from uav_search.stage9_teacher import signature
from uav_search.stage12_task import Mission, seal

QUESTIONS = {
    'help': 'Would the proposed first flight provide useful missing evidence to its camera teammate, improving the chance of jointly locating both beacons versus suppressing this first packet? Consider existing certainty, reachability and reliability.',
    'regret': 'Would choosing the proposed first flight instead of the alternative waste the opportunity to help the team? Consider redundancy, low delivery probability, camera coverage and the optional follow-up.',
}


FOLLOWUP = {
    'lost': 'The scout already chose the proposed first flight. Its first message FAILED to arrive. Would the optional next flight from that position, rather than stopping, now fill a significant information gap and improve joint mission success enough to justify its cost?',
    'arrived': 'The scout already chose the proposed first flight. Its first message ARRIVED. Would the optional next flight from that position still be worth its cost for joint success? A weaker repeat to the same recipient adds no information.',
}


def query(teacher, state, prompts):
    for attempt in range(4):
        try:
            body = dict(
                model=teacher.model,
                state=state,
                questions={k: dict(type='noul', instructions=v) for k, v in prompts.items()},
            )
            response = teacher.client.post(teacher.endpoint, json=body)
            response.raise_for_status()
            obj = response.json()
            answers = {k: float(obj['answers'][k]['noul']) for k in prompts}
            if obj['model'] == 'decision-model' and all(0 <= v <= 1 for v in answers.values()):
                return dict(model=obj['model'], **answers)
            raise ValueError('Invalid response')
        except Exception as err:
            if attempt == 3:
                raise RuntimeError(f'Failed JEV request: {type(err).__name__}') from None
            time.sleep(2**attempt)


def questions(env):
    return [env.question(i, h, j) for i in range(env.n) for h in range(2) for j in range(2)]


def acquire(root, split, teacher, rescue=False):
    prompts = FOLLOWUP if rescue else QUESTIONS
    env = Mission(root, split, rescue=rescue)
    items = questions(env)
    folder = root / split
    folder.mkdir(exist_ok=True)
    seal(folder / 'questions.json', dict(questions=prompts, items=items))
    key = signature([prompts, items])
    path = folder / 'scores.json'
    data = read(path) if path.exists() else dict(signature=key, scores=[])
    if data['signature'] != key:
        raise ValueError('Input mismatch')
    with ThreadPoolExecutor(4) as pool:
        start = len(data['scores'])
        for result in pool.map(lambda item: query(teacher, item, prompts), items[start:]):
            data['scores'].append(result)
            if len(data['scores']) % 16 == 0:
                atomic(path, data)
                print(split, len(data['scores']), len(items), flush=True)
    atomic(path, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--rescue', action='store_true')
    args = parser.parse_args()
    teacher = BailianDecisionTeacher()
    try:
        for split in ['calib', 'train', 'test']:
            acquire(args.root, split, teacher, args.rescue)
    finally:
        teacher.close()
