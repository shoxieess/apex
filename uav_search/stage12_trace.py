"""Reproduce and export individual sampled action credits for the first seed of the fusion arm."""

import argparse
import csv
from pathlib import Path

import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage12 import Rollouts, group_advantage, load_scout, optimize
from uav_search.stage12_mining import rank, scores, select
from uav_search.stage12_rescue import rank_rescue
from uav_search.stage12_task import Mission


def export(root, rescue):
    env = Mission(root, 'train', rescue=rescue)
    seed = env.spec['seeds'][0]
    ranks, raw = rank_rescue(root, env) if rescue else rank(root, env)
    chosen = select(env, ranks, 'fusion', seed)
    no_teacher = set(select(env, ranks, 'features', seed))
    model_scores = scores(root, env)
    folder = root / str(seed) / 'fusion'
    info = read(folder / 'train.json')
    if info['verified'] != chosen.tolist():
        raise ValueError('Wrong selected layouts')
    entries = []

    def record(step, ids, p, a, r, b, route, success, reward, w, adv, trace):
        base = group_advantage(reward).numpy()
        ids, p, a, r, b, route, success, reward, w, adv = [
            v.numpy() for v in (ids, p, a, r, b, route, success, reward, w, adv)
        ]
        for m, pos in enumerate(trace.get('positions', [])):
            i = ids[pos]
            for h in range(2):
                for draw, j in enumerate(a[pos, h]):
                    key = pos, h, draw
                    delivered = r[key]
                    values = trace['team'][m][h]
                    d = values[j] - values[1 - j]
                    entries.append(
                        dict(
                            step=step,
                            batch_slot=pos,
                            draw=draw,
                            layout=i,
                            history=h,
                            selected_without_teacher=i in no_teacher,
                            priority=ranks['fusion'][i],
                            start=env.start[i, 2],
                            recipient=j,
                            turn=env.first[i, j],
                            teacher_1=model_scores[i, h, j, 0],
                            teacher_2=model_scores[i, h, j, 1],
                            prior=env.prior[i, h, j],
                            other=env.prior[i, h, 1 - j],
                            old_probability=p[pos, h, j],
                            receipt=delivered,
                            extra=b[key],
                            route_a=route[key][0],
                            route_b=route[key][1],
                            correct=success[key],
                            return_net=reward[key],
                            gain=trace['gain'][m][h][j],
                            net=trace['net'][m][h][j],
                            action_delta=d,
                            interaction=trace['change'][m],
                            weight=w[pos, h],
                            continuation_delta=trace['second'][m][h][2 * j + delivered] if rescue else '',
                            original_adv=base[key],
                            first_adv=adv[key][0],
                            second_adv=adv[key][1],
                        )
                    )

    actor, logs = optimize(Rollouts(env), 'fusion', seed, chosen, raw, recorder=record)
    original = load_scout(folder / 'actor.pt').state_dict()
    if logs != info['rounds'] or not all(torch.equal(x, original[k]) for k, x in actor.state_dict().items()):
        raise ValueError('Trace does not correspond to trained actor')
    with (root / 'action_credit.csv').open('w') as f:
        out = csv.DictWriter(f, fieldnames=entries[0])
        out.writeheader()
        out.writerows(entries)
    print(root, len(entries), sum(x['weight'] > 0 for x in entries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.root, False)
    export(args.root / 'rescue', True)
