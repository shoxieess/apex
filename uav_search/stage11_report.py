"""Paired deployment tests. Each intervention changes exactly one communication link."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage11 import Bank, Team, exact, load_model
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage11_task import SILENT, Search


def interval(x):
    # Resample whole layouts with all seeds, target combinations, and both histories still paired.
    x = np.asarray(x, dtype=float).mean(0).reshape(-1, 8).mean(1)
    sampled = np.random.default_rng(11501).choice(x, (5000, len(x)), replace=True).mean(1)
    return [x.mean().item(), *np.quantile(sampled, [0.025, 0.975]).tolist()]


@torch.no_grad()
def audit(bank, model, seed):
    s = bank.search
    idx = torch.arange(len(bank.cases))
    scan, route, _ = bank.forward(model, idx)
    _, _, joint = exact(route, bank.success)
    chosen = scan.argmax(-1)
    best = route.argmax(-1)
    correct = bank.success[:, None].expand(-1, 3, -1, -1).gather(-1, best[..., None]).squeeze(-1)
    reward = correct.prod(-1)
    need = torch.tensor([r['need'] for r in bank.cases])
    ack = bank.ack.clone()
    ack[..., :2] = 0.5
    blind = model.scan(ack).argmax(-1)
    # Swap only the two ACK strengths, keeping the cameras' actual private evidence fixed.
    fake = bank.ack.clone()
    fake[..., :2] = fake[..., :2].flip(-1)
    misdirected = model.scan(fake).argmax(-1)
    silent = reward[:, SILENT]
    actual = reward[idx, chosen]
    alternative = reward[idx, 1 - chosen]
    unrelated = 1 - chosen
    if not torch.equal(best[idx, chosen, unrelated], best[:, SILENT][idx, unrelated]):
        raise ValueError('Cross-receiver leakage')
    if not torch.equal(chosen, chosen[idx // 4 * 4]):
        raise ValueError('Scout was given hidden target identities')
    # Demand and evidence held constant: changing the missing beacon alone cannot change the silent plan.
    other = idx ^ torch.where(need == 0, 2, 1)
    if not torch.equal(best[:, SILENT], best[other, SILENT]):
        raise ValueError('Missing beacon leaked')
    if (silent + silent[other] > 1).any():
        raise ValueError('Non-disjoint goals')
    torch.manual_seed(seed)
    init = Team().scan(bank.ack).argmax(-1)
    swap = idx ^ 4
    motion = best[idx, chosen] != best[:, SILENT]
    first = torch.tensor(
        [
            [s.routes[p][a][1][0] for a in range(len(s.routes[p]))] + [-1] * (s.width - len(s.routes[p]))
            for p in range(128)
        ]
    )
    start = torch.tensor([r['start'][:2] for r in bank.cases])
    first_change = (
        first[start[idx, need], best[idx, chosen, need]] != first[start[idx, need], best[idx, SILENT, need]]
    )
    # For the same two physical actions, measure how their team advantage shifts between histories.
    gap = reward[:, 0] - reward[:, 1]
    prob_gap = joint[:, 0] - joint[:, 1]
    interaction = torch.where(need == 0, 1, -1) * (gap - gap[swap])
    # Even a silent oracle knowing the flight graph and every camera return can guess
    # only one of the two equiprobable sources after conditioning on the available evidence.
    feasible = bank.success.amax(-1).prod(-1)
    ceiling = 0.5 * torch.maximum(feasible, feasible[other])
    if (silent + silent[other] > 2 * ceiling).any():
        raise ValueError('Invalid no-delivery bound')
    metrics = dict(
        initial_match=init == need,
        match=chosen == need,
        paired_match=(chosen == need) & (chosen[swap] == need[swap]),
        switch=chosen != chosen[swap],
        success=actual,
        silent=silent,
        delta=actual - silent,
        blind=reward[idx, blind],
        blind_delta=actual - reward[idx, blind],
        swapped=reward[idx, misdirected],
        alternative=alternative,
        changed=motion[idx, need],
        changed_first=first_change,
        receiver_help=correct[idx, chosen, need] > correct[idx, SILENT, need],
        receiver_harm=correct[idx, chosen, need] < correct[idx, SILENT, need],
        saved=actual > silent,
        hurt=actual < silent,
        feasible=feasible,
        silent_bound=ceiling,
        above_bound=actual - ceiling,
        gap_a_weak=torch.where(need == 0, gap, gap[swap]),
        gap_b_weak=torch.where(need == 1, gap, gap[swap]),
        interaction=interaction,
        strict_reversal=(interaction == 2),
        double_success=actual * actual[swap],
        physical_a=reward[:, 0],
        physical_b=reward[:, 1],
        policy_interaction=torch.where(need == 0, 1, -1) * (prob_gap - prob_gap[swap]),
    )
    rows = []
    for k, c in enumerate(bank.cases):
        layout = s.layouts[c['index']]
        branch = int(chosen[k])
        p = layout.start
        options = [s.routes[p[j]][int(best[k, branch, j])] for j in (0, 1)]
        rows.append(
            dict(
                seed=seed,
                layout=c['index'],
                a_target=c['targets'][0],
                b_target=c['targets'][1],
                need=c['need'],
                a_start=p[0],
                b_start=p[1],
                c_start=p[2],
                a_contrast=c['prior'][0],
                b_contrast=c['prior'][1],
                a_relay=layout.relays[0],
                b_relay=layout.relays[1],
                scan=layout.relays[branch],
                recipient=branch,
                packet=c['packet'][branch],
                a_path=options[0][1],
                b_path=options[1][1],
                a_end=options[0][0],
                b_end=options[1][0],
                a_hit=int(correct[k, branch, 0]),
                b_hit=int(correct[k, branch, 1]),
                **{name: v[k].item() for name, v in metrics.items()},
            )
        )
    return {k: v.double().numpy() for k, v in metrics.items()}, rows


def report(root):
    manifest = read(root / 'frozen.json')
    bank = Bank(Search(root, 'test'))
    all_metrics = []
    summary = {}
    with (root / 'evaluation.csv').open('w') as f:
        for i, seed in enumerate(bank.search.spec['model_seeds']):
            path = root / str(seed) / 'actor.pt'
            if digest(path) != manifest[str(seed)]:
                raise ValueError('Frozen actor mismatch')
            metrics, rows = audit(bank, load_model(path), seed)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            summary[str(seed)] = {k: float(v.mean()) for k, v in metrics.items()}
            all_metrics.append(metrics)
    averages = {k: interval([m[k] for m in all_metrics]) for k in all_metrics[0]}
    results = dict(
        layouts=len(bank.search.layouts),
        per_seed=len(bank.cases),
        seeds=summary,
        mean_and_layout_ci=averages,
        test_digest=digest(root / 'test_layouts.json'),
    )
    atomic(root / 'summary.json', results)
    print(averages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(1)
    report(parser.parse_args().root)
