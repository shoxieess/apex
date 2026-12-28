"""Resample the team returns of all sender and interaction terms. Never used for optimization."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage10 import collect
from uav_search.stage9_perception import atomic
from uav_search.stage10_credit import Proposal, integrated_pair
from uav_search.stage10_policy import Controller, Rollouts, World


def stats(values):
    return dict(mean=float(values.mean()), mc_se=float(values.std(ddof=1) / np.sqrt(len(values))))


def run(root):
    with (root / 'credits.csv').open() as f:
        rows = list(csv.DictReader(f))
    chosen = [r for r in rows if r['gated'] == 'True' or float(r['full_credit']) or float(r['thin_credit'])]
    counts = {k: dict(total=0, same=0, clear=0) for k in ['sender', 'interaction']}
    output = []
    for row in chosen:
        folder = root / row['folder']
        spec = read(folder.parent / 'protocol.json')
        data = read(folder / 'update.json')
        i = data['iteration']
        torch.manual_seed(spec['seed'])
        model = Controller()
        if i:
            ckpt = torch.load(folder.parent / f'round-{i - 1:02}' / 'checkpoint.pt', weights_only=True)
            model.load_state_dict(ckpt['model'])
        elif spec.get('focus'):
            model.load_state_dict(torch.load(root / 'actor.pt', weights_only=True))
        engine = Rollouts(World(root, spec, 'train'), model.eval())
        edge = Proposal(**data['pool'][int(row['candidate'])])
        episode = collect(engine, spec, i, np.random.default_rng(spec['seed'] + i))[edge.episode]
        if [list(x[1]) for x in episode[0]] != data['runs'][edge.episode]['actions']:
            raise ValueError('Replay mismatch')
        seeds = np.random.default_rng(61017).integers(0, 2**31, size=4096)
        samples = []
        for missing in (False, True):
            state, acts, _ = edge.states(episode, missing)
            pairs, _ = integrated_pair(engine, state, acts, edge, seeds)
            samples.append(np.array([p['reward'] - q['reward'] for p, q in pairs]))
        output.append(
            dict(
                folder=row['folder'],
                candidate=int(row['candidate']),
                seeds=len(seeds),
                full=stats(samples[0]),
                thin=stats(samples[1]),
                interaction=stats(samples[1] - samples[0]),
            )
        )
        for key, estimate in [
            ('full_credit', 'full'),
            ('thin_credit', 'thin'),
            ('interaction', 'interaction'),
        ]:
            if key == 'interaction' and row['gated'] != 'True':
                continue
            if not float(row[key]):
                continue
            result = output[-1][estimate]
            summary = counts['interaction' if key == 'interaction' else 'sender']
            summary['total'] += 1
            if result['mean'] * float(row[key]) > 0:
                summary['same'] += 1
                if abs(result['mean']) > 1.96 * result['mc_se']:
                    summary['clear'] += 1
        engine.policy.cache_clear()
        print(len(output), len(chosen), counts, flush=True)
    atomic(root / 'examples.json', dict(counts=counts, cases=output))
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args().root)
