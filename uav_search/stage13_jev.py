"""Blind path mining. Two typed nominations per pilot, no score used as a reward."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.grpo_stage6 import read
from uav_search.stage9_perception import atomic
from uav_search.stage9_teacher import signature
from uav_search.stage12_jev import query
from uav_search.stage12_task import seal
from uav_search.stage13_scene import AXES, CODES, TURNS
from uav_search.stage13_task import EMPTY, WAIT, WORDS, sample

PATHS = {
    'early': 'Would removing B0 from A while keeping C1 fixed materially reduce correct localization? B0 must have delivered a useful extra clue in the observed history.',
    'late': 'Would removing C1 from A while keeping B0 fixed materially reduce correct localization? C1 must have delivered a useful extra clue in the observed history.',
    'joint': 'Are BOTH B0 and C1 essential together in the observed history? Neither may be redundant. The pair should improve A more than the sum of their isolated gains.',
    'ack': 'Did feedback that B0 arrived help C choose a better flight or save a flight? C1 should improve team utility over what C would typically do if that receipt were hidden, keeping B0 at A.',
    'waste': 'Did C1 spend a flight to deliver a redundant clue that adds almost nothing to A given the archive and B0? A hold or a dropped packet is not such a delivered duplicate.',
}
DEMAND = {
    f'{direction}_{who}': f'Is the extra help from the {event} packet substantially {direction} in OBSERVED than in ALTERNATE? Keep both actions and delivery outcomes fixed. Compare removing only {event} from A within each archive. An absent packet cannot differ.'
    for direction in ('higher', 'lower')
    for who, event in (('b', 'B0'), ('c', 'C1'))
}
PROMPTS = {**PATHS, **DEMAND}


def symbols(word):
    return {axis: int(x - 1) for axis, x in zip(AXES, WORDS[word], strict=True) if x}


def pilots(env, batch, old, rng, *, fixed=None):
    items = []
    for i, g in enumerate(batch.g):
        h, other = batch.h[i]
        y = int(rng.integers(4)) if fixed is None else int(fixed[i][0])
        receipt = [EMPTY, EMPTY]
        events = []
        actions = []
        # Stratify discovery only. The GRPO draw never uses this intervention.
        paired_probe = fixed is not None or bool(rng.random() < 0.5)
        for j, n in enumerate('BC'):
            status = env.status[g, h, receipt[0], receipt[1], y]
            probs = old.scout[i, j, status]
            eps = env.spec['pilot_exploration']
            proposal = (1 - eps) * probs + eps * np.array([1 / 3, 1 / 3, 1 / 3, 0])
            if paired_probe:
                proposal[WAIT] = 0.0
            action = int(sample(proposal / proposal.sum(), rng)) if fixed is None else int(fixed[i][1 + j])
            actions.append(action)
            delivered = bool(
                (paired_probe or rng.random() < batch.q[i, j, action]) and env.readable[j, g, y, action]
            )
            receipt[j] = action if delivered else EMPTY
            reading = env.record(g, y, n, action)
            events.append(
                dict(
                    id=n + str(j),
                    move='hold' if action == WAIT else AXES[action],
                    rotation=None if reading is None else int(TURNS[reading['leg']]),
                    reading=reading,
                    delivered=delivered,
                    forecast_probability=dict(zip(AXES, batch.q[i, j, :3].tolist(), strict=True)),
                    policy_before_exploration=np.round(probs, 3).tolist(),
                )
            )
        rb, rc = receipt
        word = env.memory[g, h, rb, rc, y]
        route = old.berth[word]
        state = dict(
            task='One distressed boat, four equally likely berths. A must choose one camera direction. B and C can only read remote masts. A received row, column or parity bits narrow down the berth. Two distinct dimensions identify it, repeats do not. Each scan costs 0.055 and a hold is free.',
            code_order=list(AXES),
            reliable_survey_channel=paired_probe,
            berth_codes=[list(x) for x in CODES],
            observed_archive=symbols(env.memory[g, h, EMPTY, EMPTY, y]),
            alternate_archive=symbols(env.memory[g, other, EMPTY, EMPTY, y]),
            timeline='B0 flies first. A reports which dimensions it has to C before C1 flies. A then acts once. Scout probability order is row, column, parity, hold. ALTERNATE replaces only the archive.',
            scout_events=events,
            receiver=dict(
                id='A2',
                inbox=symbols(word),
                route=int(sample(route, rng)),
                distribution=route.round(3).tolist(),
            ),
        )
        # Only state leaves this process. Local indices never enter the request.
        items.append(dict(state=state, b=actions[0], c=actions[1], rb=rb, rc=rc, y=y))
    return items


def eligible(item):
    b, c = item['rb'] != EMPTY, item['rc'] != EMPTY
    paths = (
        (['early', 'ack'] if b else []) + (['late', 'waste'] if c else []) + (['joint'] if b and c else [])
    )
    demand = [k for k in DEMAND if (b if k.endswith('_b') else c)]
    return paths, demand


def nominate(scores, item):
    if scores.get('model') != 'decision-model' or any(
        not math.isfinite(scores[k]) or not 0 <= scores[k] <= 1 for k in PROMPTS
    ):
        raise ValueError('Invalid teacher answer')
    identity = signature(item['state'])
    return [max(pool, key=lambda k: (scores[k], signature([identity, k]))) for pool in eligible(item) if pool]


def mine(folder, batch, items, offline=False, teacher=None):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(prompts=PROMPTS, contexts=batch.to_dict(), pilots=items)
    path = folder / 'scores.json'
    requests = folder / 'requests.json'
    key = signature(manifest)
    if offline and not (requests.exists() and path.exists()):
        raise FileNotFoundError('Offline audit requires completed nominations')
    seal(requests, manifest)
    data = read(path) if path.exists() else dict(signature=key, scores=[])
    scores = data['scores']
    if data['signature'] != key or len(scores) > len(items):
        raise ValueError('Teacher cache mismatch')
    if len(scores) != len(items):
        if offline:
            raise ValueError('Incomplete teacher answers')
        owns = teacher is None
        if owns:
            teacher = BailianDecisionTeacher(timeout=40.0)
        try:
            with ThreadPoolExecutor(4) as pool:
                for result in pool.map(
                    lambda row: query(teacher, row['state'], PROMPTS), items[len(scores) :]
                ):
                    scores.append(result)
                    atomic(path, data)
        finally:
            if owns:
                teacher.close()
    return [nominate(row, item) for row, item in zip(scores, items, strict=True)]
