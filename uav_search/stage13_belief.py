"""JEV as a receiver-side compatibility model, separate from the outcome verifier.

Each word is a *post-intervention* mailbox. Identical mailboxes share responses
across all trajectories and all snapshots. The miner is a pure function of these
JEV judgments, old policy distributions, link forecasts and public pilot events.
It never sees which berth is correct or any of the terminal detection tables.
"""

import argparse
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from uav_search import config
from uav_search.fleet_mappo import BailianDecisionTeacher, JevTeacher
from uav_search.grpo_stage6 import read
from uav_search.stage9_perception import atomic
from uav_search.stage9_teacher import signature
from uav_search.stage12_jev import query
from uav_search.stage12_task import seal
from uav_search.stage13_credit import interaction
from uav_search.stage13_response import suggest
from uav_search.stage13_scene import AXES, CODES, registry
from uav_search.stage13_task import STATUS, WORDS, protocol, put

TERMS = (('north', 'south'), ('east', 'west'), ('blue', 'orange'))
FIELDS = ('bank', 'side', 'flag')


def requests():
    questions = {}
    for i, code in enumerate(CODES):
        x, y, z = [a[b] for a, b in zip(TERMS, code, strict=True)]
        questions[f'v{i}'] = (
            f'Vessel with {x} bank, {y} side and {z} flag. Does it satisfy EVERY known rescue clue? YES if all known fields match or are absent. Even one inconsistent field means NO.'
        )
    states = [
        dict(
            task='Eliminate impossible rescue candidates from a radio log. Every known clue is reliable. A missing field can have either value. Judge each vessel independently. Multiple vessels may qualify.',
            known_rescue_clues={
                name: TERMS[j][b - 1] for j, (name, b) in enumerate(zip(FIELDS, word, strict=True)) if b
            },
        )
        for word in WORDS
    ]
    return dict(questions=questions, states=states)


def valid_model(requested, returned):
    if requested == 'decision-model':
        return returned == requested
    return (
        isinstance(returned, str)
        and bool(re.fullmatch(r'jev[-.\w]+', returned))
        and (requested == 'jev-latest' or returned == requested)
    )


def native_query(teacher, state, prompts):
    response = teacher.client.post(
        teacher.endpoint,
        json=dict(
            model=teacher.model,
            state=json.dumps(state, sort_keys=True, ensure_ascii=False),
            questions={k: dict(type='noul', instructions=v) for k, v in prompts.items()},
        ),
    )
    response.raise_for_status()
    data = response.json()
    if not valid_model(teacher.model, data['model']):
        raise ValueError('Unexpected TypeSafe model')
    values = {k: data['answers'][k]['noul'] for k in prompts}
    if not all(type(x) in (float, int) and math.isfinite(x) and 0 <= x <= 1 for x in values.values()):
        raise ValueError('Malformed TypeSafe Noul score')
    return dict(model=data['model'], **values)


def acquire(base, offline=False, provider=None, model=None):
    root = base / 'final'
    root.mkdir(exist_ok=True, parents=True)
    path = root / 'typesafe.json'
    if path.exists():
        source = read(path)
        if provider == 'bailian' or (model and model != source['model']):
            raise ValueError('Incompatible provider')
    elif provider == 'typesafe':
        source = dict(model=model or 'jev-latest')
        if not valid_model('jev-latest', source['model']):
            raise ValueError('Expected a Jev model name')
        if (root / 'teacher.json').exists() or (root / 'protocol.json').exists():
            raise ValueError('Choose a fresh base for a different teacher')
        seal(path, source)
    elif model is not None:
        raise ValueError('Use --provider typesafe to specify a Jev model')
    seal(root / 'conditional.json', read(config.ROOT / 'configs/grpo_stage13_conditional.json'))
    spec = protocol(root)
    registry(root)
    prompts = requests()
    seal(root / 'teacher-inputs.json', prompts)
    path = root / 'teacher.json'
    saved = read(path) if path.exists() else dict(signature=signature(prompts), scores=[])
    if saved['signature'] != signature(prompts):
        raise ValueError('Incompatible prompt cache')
    scores = saved['scores']
    if len(scores) < len(WORDS):
        if offline:
            raise ValueError('Incomplete receiver cache')
        native = spec['teacher_model'] != 'decision-model'
        teacher = (
            JevTeacher(spec['teacher_model'], timeout=40.0)
            if native
            else BailianDecisionTeacher(timeout=40.0)
        )
        ask = native_query if native else query
        try:
            with ThreadPoolExecutor(4) as pool:
                for score in pool.map(
                    lambda item: ask(teacher, item, prompts['questions']), prompts['states'][len(scores) :]
                ):
                    scores.append(score)
                    atomic(path, saved)
        finally:
            teacher.close()
    matrix = load_scores(root)
    print('teacher', len(matrix), 'mailboxes', matrix.shape[1], 'candidate vessels')


def load_scores(root):
    data = read(root / 'teacher.json')
    model = read(root / 'protocol.json')['teacher_model']
    if (
        data['signature'] != signature(requests())
        or read(root / 'teacher-inputs.json') != requests()
        or any(not valid_model(model, s['model']) for s in data['scores'])
        or len({s['model'] for s in data['scores']}) != 1
    ):
        raise ValueError('Wrong teacher')
    raw = np.array([[v['v' + str(j)] for j in range(4)] for v in data['scores']])
    if raw.shape != (27, 4) or not ((raw >= 0) & (raw <= 1)).all():
        raise ValueError('Bad JEV cache')
    return raw


def restore_word(archive, events, mask):
    word = 0
    for key, value in archive.items():
        word = put(word, AXES.index(key), value)
    for j, event in enumerate(events):
        if mask & (1 << j) and event['delivered']:
            word = put(word, AXES.index(event['move']), event['reading']['bit'])
    return word


def predictions(raw, old):
    # Normalized plausibilities, not an assumption of calibrated probabilities.
    mass = raw.sum(-1)
    scores = np.divide(raw, mass[:, None], out=np.full_like(raw, 0.25), where=mass[:, None] > 1e-8)
    return mass, (scores * old.berth).sum(-1)


def infer(state, mass, utility, pc, rates, spec):
    events = state['scout_events']
    b, c = [x['delivered'] for x in events]
    views = {}
    for archive in ('observed_archive', 'alternate_archive'):
        words = [restore_word(state[archive], events, j) for j in range(4)]
        values = utility[words].tolist()
        views[archive] = dict(words=words, values=values, **interaction(values))
    v, w = views.values()
    empty, after = v['words'][:2]
    # Forecast the effect of B's ACK by integrating plausible unseen C readings.
    # The simulator's unflown observations are deliberately unavailable here.
    returns = []
    for axis in range(3):
        possible = [put(after, axis, bit) for bit in (0, 1)]
        norm = mass[possible].sum()
        arrival = float(mass[possible] @ utility[possible] / norm) if norm > 1e-8 else utility[after]
        returns.append(float(utility[after] + rates[1, axis] * (arrival - utility[after]) - spec['leg_cost']))
    returns.append(float(utility[after]))
    seen, hidden = pc[STATUS[after]], pc[STATUS[empty]]
    late = events[1]['move']
    actual = 3 if late == 'hold' else AXES.index(late)
    feedback = float((seen - hidden) @ returns)
    changed = float(returns[actual] - hidden @ returns)
    tv = float(abs(seen - hidden).sum() / 2)
    score = dict(
        early=v['early'], late=v['late'], joint=v['joint'], ack=min(feedback, changed), waste=-abs(v['late'])
    )
    for key, letter in [('early', 'b'), ('late', 'c')]:
        score['higher_' + letter] = v[key] - w[key]
        score['lower_' + letter] = w[key] - v[key]
    # One mechanism and one signed information contrast, with abstention.
    # A two-step hypothesis supersedes a singleton only if both deletion tests
    # are predicted to matter. ACK is preferred for an expected coordination gain.
    floor = spec['prediction_floor']
    selected = []
    if b and score['ack'] >= spec['ack_priority'] and tv >= spec['verification']['tv']:
        selected.append('ack')
    elif b and c and min(score['joint'], score['early'], score['late']) >= floor:
        selected.append('joint')
    elif c and abs(score['late']) <= spec['verification']['redundancy']:
        selected.append('waste')
    else:
        singles = [k for k, ok in [('early', b), ('late', c)] if ok and score[k] >= floor]
        if singles:
            selected.append(max(singles, key=score.get))
    options = [d + '_' + letter for d in ('higher', 'lower') for letter, ok in [('b', b), ('c', c)] if ok]
    if options:
        best = max(options, key=score.get)
        if score[best] >= spec['contrast_priority']:
            selected.append(best)
    return dict(
        scores=score,
        chosen=selected,
        views=views,
        ack=dict(gain=feedback, selected=changed, tv=tv, utilities=returns),
    )


def propose(folder, batch, items, old, raw, spec, offline=False):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = dict(contexts=batch.to_dict(), pilots=items, teacher=signature(raw.tolist()))
    mass, utility = predictions(raw, old)
    result = [
        infer(item['state'], mass, utility, old.scout[i, 1], batch.q[i], spec) for i, item in enumerate(items)
    ]
    if 'continuation' in spec:
        for i, row in enumerate(result):
            suggest(row, mass, utility, old.scout[i, 1], batch.q[i], spec)
    if offline and not all((folder / f'{key}.json').exists() for key in ['requests', 'scores']):
        raise ValueError('No prior hypotheses')
    seal(folder / 'requests.json', manifest)
    seal(
        folder / 'scores.json',
        dict(signature=signature(manifest), scores=[r['scores'] for r in result], predictions=result),
    )
    return [row['chosen'] for row in result]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('base', type=Path)
    p.add_argument('--offline', action='store_true')
    p.add_argument('--provider', choices=['bailian', 'typesafe'])
    p.add_argument('--model')
    args = p.parse_args()
    acquire(args.base, args.offline, args.provider, args.model)
