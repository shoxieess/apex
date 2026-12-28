"""Secondary replication on stage-eight physically executed trajectories. No new simulator flights."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search import config
from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.grpo_stage6 import read, scenario
from uav_search.grpo_stage9 import protocol
from uav_search.handoff_table import ARMS, table
from uav_search.mediation_grpo import load_frozen
from uav_search.stage9_audit import dump, require, summary_evidence
from uav_search.stage9_perception import atomic
from uav_search.stage9_teacher import HELP, packet, score, signature
from uav_search.train_fleet import TURNS


def make_requests(saved, goal):
    fork = saved['fork']
    s = saved['sources']['inward']['view'][1]
    r = 'AB'.replace(s, '')

    def info(view):
        return packet(view, fork.memory.memory.origin, fork.frames[r])

    past = {v[1]: info(v) for v in fork.memory.views}
    items = []
    for name in ARMS:
        src = saved['sources'][name]
        yaw = src['frame'].yaw_deg - fork.frames[s].yaw_deg
        turn = min(TURNS, key=lambda angle: abs((angle - yaw + 180) % 360 - 180))
        state = dict(
            target=goal,
            axes='[forward,right] meters from receiver. Four 4m options: straight, left, right, back. Relevance is a category prior, not verified identity.',
            receiver_local_map=past[r],
            earlier_shared_map=past[s],
            move=dict(scout_turn_degrees=turn, new_semantic_cells=info(src['view'])),
        )
        items.append((name, HELP, state))
    return items


@torch.no_grad()
def transfer(root, online=False):
    plan = protocol(root)
    spec = plan['spec']
    source = config.ROOT / plan['settings']['previous']
    rows = [f'test-{i:02}' for i in range(24)]
    out = root / 'transfer'
    out.mkdir(exist_ok=True)
    goal = scenario(spec, 'train')[0].description
    if online:
        t = BailianDecisionTeacher()
        t.question = HELP
        try:
            for name in rows:
                folder = out / name
                folder.mkdir(exist_ok=True)
                saved = torch.load(source / name / 'views.pt', weights_only=False)
                score(folder, make_requests(saved, goal), {HELP: t})
        finally:
            t.close()
    actors = [load_frozen(source, spec, seed) for seed in spec['seeds']]
    candidates = []
    for name in rows:
        record = read(out / name / 'scores.json')
        saved = torch.load(source / name / 'views.pt', weights_only=False)
        questions = make_requests(saved, goal)
        require(
            record['signature'] == signature(questions) == signature(read(out / name / 'questions.json')),
            name,
        )
        t = table(source / name, spec)
        data = t['data']
        values = {}
        for key in (*ARMS, 'hidden'):
            probs = torch.stack([a(t['states'][key])[t['r']].softmax(-1) for a in actors])
            values[key] = (probs.double().mean(0) @ t['y'].double().T).numpy()
        for i, key in enumerate(ARMS):
            other = ARMS[1 - i]
            g = values[key] - values['hidden']
            d = values[key] - values[other]
            require(
                questions[i][2]['move']['scout_turn_degrees'] == TURNS[data['sources'][key]['action']], name
            )
            live = data['live']
            clean = not any(v['hit'] for v in [*data['initial_hits'].values(), *data['sources'].values()])
            margin = plan['settings']['margin']
            candidates.append(
                dict(
                    layout=name,
                    arm=key,
                    score=record['scores'][key]['score'],
                    **summary_evidence(questions[i][2]['move']['new_semantic_cells']),
                    verified=bool(np.all((g >= margin) & (d >= margin))),
                    g=float(g.mean()),
                    d=float(d.mean()),
                    no_early_hit=clean,
                    live_improvement=bool(
                        live[key]['success'] and not live[other]['success'] and not live['hidden']['success']
                    ),
                )
            )
    dump(out / 'candidates.csv', candidates)
    result = {}
    for field in ('score', 'confidence', 'geometry'):
        wins = []
        for a, b in zip(candidates[::2], candidates[1::2], strict=True):
            if a[field] == b[field]:
                wins.extend([(a, 0.5), (b, 0.5)])
            else:
                wins.append((max([a, b], key=lambda x: x[field]), 1.0))
        result[field] = {
            k: sum(weight * r[k] for r, weight in wins) for k in ('verified', 'live_improvement')
        }
        result[field]['clean_verified'] = sum(w * r['verified'] * r['no_early_hit'] for r, w in wins)
        result[field]['ties'] = len(wins) - len(rows)
    result['pool'] = dict(
        verified=sum(c['verified'] for c in candidates),
        clean_verified=sum(c['verified'] and c['no_early_hit'] for c in candidates),
        live_improvement=sum(c['live_improvement'] for c in candidates),
    )
    atomic(out / 'summary.json', result)
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    transfer(args.root, args.score)
