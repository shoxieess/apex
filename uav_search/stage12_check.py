"""Check frozen caches, inspect teacher-only additions and validate flight images against the locked plans."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage12 import Rollouts, load_scout
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage11_task import score_hit
from uav_search.stage12_credit import Verifier
from uav_search.stage12_live import schedule
from uav_search.stage12_plan import plan
from uav_search.stage12_task import Mission


@torch.no_grad()
def check(root, rescue):
    env = Mission(root, 'test', rescue=rescue)
    seed = str(env.spec['seeds'][0])
    actor = load_scout(root / seed / 'fusion' / 'actor.pt')
    # Compare the value calculation with independent draws from the actual training sampler.
    bank = Rollouts(env)
    ids = torch.arange(env.n)
    p, cont = actor(bank.x)
    probe = Verifier(bank.responses, ids)
    target = probe.utility(p.numpy(), cont.numpy())[0]
    rng = torch.Generator().manual_seed(40815)
    rewards = np.array([bank.sample(ids, p, cont, rng)[-1].double().mean(-1).numpy() for _ in range(128)])
    residual = rewards.mean(0) - target
    if abs(residual.mean()) > 0.005:
        raise ValueError('Reward mismatch')
    report = read(root / 'mining.json')
    f, j = [set(report['methods'][name]['first_ids']) for name in ('features', 'fusion')]
    if rescue:
        from uav_search.stage12_rescue import critical, second_values

        active = critical(second_values(probe), env.spec)
    else:
        active = probe.values()['conditional']
    policy = read(root / 'protocol.json')
    rounds = []
    for n in policy['seeds']:
        for arm in policy['arms']:
            label = f'{n}/{arm}'
            path = root / label
            update = read(path / 'train.json')
            ids = set(update['verified'])
            if len(ids) > policy['verification_budget'] and arm != 'all':
                raise ValueError('Verification quota exceeded')
            for step in update['rounds']:
                group = step['ids']
                if any(group[pos] not in ids for pos in step['labels'].get('positions', [])):
                    raise ValueError('Credit outside selected pool')
                rounds.append(len(group) * 2 * policy['group'])
    flights = []
    if (root / 'live').exists():
        plan(root, rescue)
        locked = root / 'live_plan.json'
        for i, run in enumerate(read(locked)['runs']):
            folder = root / 'live' / str(i)
            actual = read(folder / 'flight.json')
            if any(actual[k] != v for k, v in run.items()) or actual['plan_sha256'] != digest(locked):
                raise ValueError('Plan mismatch')
            steps = schedule(env, run)
            if actual['result'] in ('success', 'failure'):
                if any(a['actions'] != b['actions'] for a, b in zip(actual['steps'], steps, strict=True)):
                    raise ValueError('Flight command mismatch')
                for t, checks in [('start', actual['initial'])] + [
                    (e['tick'], e['sensors']) for e in actual['steps']
                ]:
                    for n, c in checks.items():
                        if c['reused'] or digest(folder / f'{t}-{n}.png') != c['fresh_digest']:
                            raise ValueError('Invalid image')
                if actual['correct'] != [
                    score_hit(h, k, env.search.spec)
                    for h, k in zip(actual['hits'], run['targets'], strict=True)
                ]:
                    raise ValueError('Wrong detector return')
            flights.append(
                dict(
                    result=actual['result'],
                    correct=actual.get('correct'),
                    layout=run['layout'],
                    actions=run['actions'],
                    frames=len(list(folder.glob('*.png'))),
                )
            )
    stats = dict(
        sample_bias=float(residual.mean()),
        sample_mae=float(abs(residual).mean()),
        trajectories=sum(rounds),
        selected_overlap=len(f & j),
        added=len(j - f),
        positive_added=int(active[list(j - f)].sum()),
        positive_dropped=int(active[list(f - j)].sum()),
        flights=flights,
    )
    atomic(root / 'audit.json', stats)
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    torch.set_num_threads(1)
    check(root, False)
    check(root / 'rescue', True)
