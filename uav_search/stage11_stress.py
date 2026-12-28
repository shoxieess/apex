"""Post-freeze diagnostic. Change one camera's prior quality while leaving the other at 0.5."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage11 import load_model
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage11_task import ASSIGNMENTS, Search


@torch.no_grad()
def response(s, model, levels):
    # Given the signal contrast m, the prior sign is correct with probability (1+m)/2.
    # Integrate the independent signs and all beacon assignments instead of drawing outcomes.
    layouts = s.layouts
    p = np.array([v.start[:2] for v in layouts])
    gain = torch.tensor([v.radio for v in layouts])
    ack = torch.tensor([v.scout_input(levels) for v in layouts])
    score = model.scan(ack).softmax(-1)
    chart = torch.from_numpy(s.charts[p])
    mask = torch.from_numpy(s.mask[p])
    visibility = model.visibility(chart).squeeze(-1).sigmoid()
    success = torch.zeros((len(layouts), 2), dtype=torch.float64)
    for targets in ASSIGNMENTS:
        hit = (
            torch.from_numpy(s.truth[p])
            .gather(-1, torch.tensor(targets)[None, :, None, None].expand(len(p), 2, s.width, 1))
            .squeeze(-1)
        )
        orientation = 1 - 2 * torch.tensor(targets)
        for signs in product([1, -1], repeat=3):
            radio_sign = signs[-1]
            level = torch.tensor(levels)
            prior = level * orientation * torch.tensor(signs[:2])
            pkt = radio_sign * gain[:, None] * orientation * torch.eye(2)
            evidence = torch.stack((prior.expand_as(pkt), pkt), dim=-1)
            route = (visibility[:, None] * model.decoder(evidence).softmax(-1).unsqueeze(-2)).sum(-1)
            chosen = route.masked_fill(~mask[:, None], -1).argmax(-1)
            correct = hit[:, None].expand(-1, 2, -1, -1).gather(-1, chosen[..., None]).squeeze(-1).prod(-1)
            prob = ((1 + level * torch.tensor(signs[:2])) / 2).prod()
            error = 0.32 * (1 - gain)
            weight = prob * (error if radio_sign < 0 else (1 - error)) * 0.25
            success += correct * weight
    return score, success


def measure(s, model):
    curves = []
    flips = []
    for j in (0, 1):
        choices = []
        for m in [0.1, 0.35, 0.45, 0.5, 0.55, 0.65, 0.9]:
            levels = [0.5, 0.5]
            levels[j] = m
            probs, success = response(s, model, levels)
            selected = probs.argmax(-1)
            choices.append(selected)
            gap = success[:, j] - success[:, 1 - j]
            informative = gap.abs() > 0.01
            matched = selected == success.argmax(-1)
            curves.append(
                dict(
                    receiver=j,
                    level=m,
                    chosen=float((selected == j).float().mean()),
                    probability=float(probs[:, j].mean()),
                    mean_team_advantage=float(gap.mean()),
                    decisive=int(informative.sum()),
                    aligned=int((matched & informative).sum()),
                    team=float(success[torch.arange(len(selected)), selected].mean()),
                )
            )
        flips.append(float(((choices[0] == j) & (choices[-1] != j)).float().mean()))
    return dict(curves=curves, paired=flips)


def run(root):
    s = Search(root, 'test')
    results = {}
    for seed in s.spec['model_seeds']:
        path = root / str(seed) / 'actor.pt'
        if digest(path) != read(root / 'frozen.json')[str(seed)]:
            raise ValueError('Weights changed')
        results[str(seed)] = measure(s, load_model(path))
    atomic(root / 'stress.json', results)
    for seed, r in results.items():
        print(
            seed,
            r['paired'],
            [
                (x['level'], round(x['chosen'], 2), round(x['mean_team_advantage'], 3))
                for x in r['curves'][:7]
            ],
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args().root)
