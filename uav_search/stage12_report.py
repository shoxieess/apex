"""Exhaustive evaluation performed only after locking the actors, including blind matched-budget retrieval."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage12 import load_scout
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage12_credit import Responses, Verifier
from uav_search.stage12_mining import rank
from uav_search.stage12_rescue import critical, rank_rescue, second_values
from uav_search.stage12_task import Mission, protocol


def csv_out(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def bounds(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def difference(x):
    # x is seed x layout. Retain each seed's paired model comparison on the same resampled layouts.
    rng = np.random.default_rng(12145)
    by_seed = x.mean(1)
    layouts = rng.integers(0, x.shape[1], size=(5000, x.shape[1]))
    seeds = rng.integers(0, len(by_seed), size=(5000, len(by_seed)))
    both = x[seeds[:, :, None], layouts[:, None, :]].mean((1, 2))
    return dict(
        delta=float(x.mean()),
        seed_deltas=by_seed.tolist(),
        layout_ci=bounds(x.mean(0)[layouts].mean(1)),
        two_way_ci=bounds(both),
    )


def mining(root, env, verifier):
    follow = env.spec.get('rescue')
    ranks, gap = rank_rescue(root, env) if follow else rank(root, env)
    labels = verifier.values()
    if follow:
        delta = second_values(verifier)
        labels['conditional'] = critical(delta, env.spec)
        est = read(root / env.split / 'estimates.json')
        gap = np.zeros_like(labels['gap'])
    valid = labels['conditional']
    count = int(valid.sum())
    k = env.spec['verification_budget']
    result = dict(
        positives=count,
        random_hits=k * count / env.n,
        raw_direction=float((gap * labels['gap'] > 0).mean()),
        reversals=int(((labels['gap'].prod(-1) < 0) & labels['gate'].all(-1)).sum()),
    )
    if follow:
        result.pop('raw_direction')
        result.pop('reversals')
        result['sign_accuracy'] = {k: float((np.asarray(v) * delta > 0).mean()) for k, v in est.items()}
    report = {}
    stats = []
    rng = np.random.default_rng(12812)
    draw = rng.integers(0, env.n, size=(5000, env.n))
    for key, score in ranks.items():
        if key in ('unpaired', 'first_only'):
            continue
        order = np.argsort(-score, kind='stable')
        prevalence = valid[order]
        cases = []
        for size in (12, 24, k, 96):
            hit = int(prevalence[:size].sum())
            cases.append(dict(budget=size, hits=hit, precision=hit / size, recall=hit / max(1, count)))
        report[key] = dict(
            curve=cases,
            top_hits=cases[2]['hits'],
            ap=float((prevalence * prevalence.cumsum() / np.arange(1, len(score) + 1)).sum() / max(1, count)),
            first_ids=order[:k].tolist(),
        )
        sampled = np.take_along_axis(draw, np.argsort(-score[draw], axis=1, kind='stable')[:, :k], axis=1)
        stats.append((key, valid[sampled].mean(1)))
    boot = dict(stats)
    result['precision_delta_ci'] = {k: bounds(boot['fusion'] - v) for k, v in stats if k != 'fusion'}
    result['precision_delta_ci']['random'] = bounds(boot['fusion'] - valid[draw].mean(1))
    result['methods'] = report
    rows = []
    for i in range(env.n):
        for h in (0, 1):
            for j in (0, 1):
                rows.append(
                    dict(
                        layout=i,
                        history=h,
                        recipient=j,
                        turn=env.first[i, j],
                        follow_turn=env.next[i, j],
                        follow_recipient=env.follow[i, j],
                        prior=env.prior[i, h, j],
                        other=env.prior[i, h, 1 - j],
                        q=env.q[i, j, 0],
                        delivery=env.link[i, j, 0],
                        jev_gap=gap[i, h] * (1 - 2 * j),
                        gain=labels['gain'][i, h, j],
                        net=labels['net'][i, h, j],
                        value=labels['team'][i, h, j],
                        relative=labels['gap'][i, h] * (1 - 2 * j),
                        interaction=labels['change'][i],
                        gate=labels['gate'][i, h],
                        positive=valid[i],
                        **{k: v[i] for k, v in ranks.items()},
                    )
                )
    if follow:
        for row in rows:
            idx = (row['layout'], row['history'], row['recipient'])
            row.pop('jev_gap')
            row.update(
                extra_lost=delta[idx][0],
                extra_arrived=delta[idx][1],
                jev_lost=est['raw'][idx[0]][idx[1]][idx[2]][0] + 0.5,
                jev_arrived=est['raw'][idx[0]][idx[1]][idx[2]][1] + 0.5,
            )
    csv_out(root / env.split / 'credit.csv', rows)
    return result


@torch.no_grad()
def one(env, actor, verifier, greedy):
    p, c = actor(torch.tensor(env.x))
    action = p.argmax(-1).numpy()
    pi = np.eye(2)[action]
    cont = (c.numpy() > 0.5).astype(float)
    u, success, extra = verifier.utility(pi, cont)
    g_u, g_success, _ = greedy.utility(pi, cont)
    labels = verifier.values(cont)
    gap = labels['gap']
    # Withhold first packet after acknowledging its arrival. Second action and delivery law stay fixed.
    withheld = (labels['net'] * pi).sum(-1)
    masked = env.x.copy()
    masked[:, :, :, :2] = 0.5
    a0, c0 = actor(torch.from_numpy(masked))
    blind = verifier.utility(np.eye(2)[a0.argmax(-1).numpy()], (c0.numpy() > 0.5).astype(float))[0]
    shadow = verifier.utility(pi[:, ::-1], cont)[0]
    regret = verifier.best_utility() - u
    # Require both counterfactual histories to have different optimal first actions by >= 2pp,
    # holding the suffix to its own optimal action given receipt.
    best = (verifier.table[..., 0].max(-1) * verifier.receipt).sum(-1)
    margin = best[..., 0] - best[..., 1]
    reversal = (margin.prod(-1) < 0) & (abs(margin).min(-1) >= env.spec['effect_floor'])
    both = (action == best.argmax(-1)).all(-1)
    measures = dict(
        utility=u,
        success=success,
        extra=extra,
        regret=regret,
        greedy_success=g_success,
        greedy_utility=g_u,
        withdraw_loss=withheld,
        blind_loss=u - blind,
        alternative_loss=u - shadow,
        switches=np.repeat((action[:, 0] != action[:, 1])[:, None], 2, 1),
        receipt_response=(np.abs(cont[:, :, :, 0] - cont[:, :, :, 1]) * pi).sum(-1),
    )
    d2 = second_values(verifier)
    mass = pi[..., None] * verifier.receipt
    measures.update(
        extra_return=(mass * cont * d2).sum((2, 3)),
        missed_extra=(mass * (1 - cont) * np.maximum(d2, 0)).sum((2, 3)),
        waste=(mass * cont * np.maximum(-d2, 0)).sum((2, 3)),
        ack_value=(mass * d2 * (cont - cont[..., ::-1])).sum((2, 3)),
    )
    return measures, action, cont, gap, reversal, both


def evaluate(root, env, receiver, manifest):
    spec = env.spec
    probes = Responses(env)
    verifier = Verifier(probes, np.arange(env.n))
    greedy = Verifier(probes, np.arange(env.n), True)
    if receiver == spec['receiver']:
        atomic(root / 'mining.json', mining(root, env, verifier))
    rows = []
    results = {}
    all_utility = {}
    for arm in spec['arms']:
        records = []
        rev_correct = []
        for seed in spec['seeds']:
            key = f'{seed}/{arm}'
            path = root / key / 'actor.pt'
            if digest(path) != manifest[key]:
                raise ValueError('Actor mismatch')
            measures, action, cont, gap, reversal, both = one(env, load_scout(path), verifier, greedy)
            records.append(measures)
            rev_correct.append(int(both[reversal].sum()))
            for i in range(env.n):
                for h in (0, 1):
                    a = action[i, h]
                    rows.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            layout=i,
                            history=h,
                            recipient=a,
                            turn=env.first[i, a],
                            if_lost=cont[i, h, a, 0],
                            if_delivered=cont[i, h, a, 1],
                            gap=gap[i, h],
                            oracle_reversal=reversal[i],
                            both_optimal=both[i],
                            **{k: v[i, h] for k, v in measures.items()},
                        )
                    )
        utility = np.array([r['utility'].mean(1) for r in records])
        all_utility[arm] = utility
        results[arm] = dict(
            **{k: float(np.mean([r[k] for r in records])) for k in measures},
            by_seed=utility.mean(1).tolist(),
            reversal_correct=rev_correct,
            reversal_layouts=int(reversal.sum()),
        )
    csv_out(root / f'evaluation-{receiver}.csv', rows)
    deltas = {k: difference(all_utility['fusion'] - v) for k, v in all_utility.items() if k != 'fusion'}
    checks = {
        k: difference(all_utility[k] - all_utility['team'])
        for k in ['jev', 'random', 'features', 'all', 'rule']
    }
    return dict(
        arms=results,
        fusion_minus=deltas,
        vs_team=checks,
        full_information_ceiling=float(verifier.best_utility().mean()),
        silent=float(verifier.silent.mean()),
    )


def report(root, rescue=False):
    spec = protocol(root, rescue)
    manifest = read(root / 'frozen.json')
    for k, d in manifest.items():
        if k.endswith('.json') and d != digest(root / k):
            raise ValueError('Input mismatch')
    out = {}
    for receiver in [spec['receiver'], *spec['transfer']]:
        env = Mission(root, 'test', receiver, rescue=rescue)
        out[str(receiver)] = evaluate(root, env, receiver, manifest)
        print(
            receiver, {k: round(v['utility'], 6) for k, v in out[str(receiver)]['arms'].items()}, flush=True
        )
    atomic(root / 'results.json', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--rescue', action='store_true')
    torch.set_num_threads(1)
    args = parser.parse_args()
    report(args.root, args.rescue)
