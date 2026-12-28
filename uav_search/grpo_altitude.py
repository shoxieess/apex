"""Paired altitude sensitivity check using frozen stage-three checkpoints."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from uav_search.fleet_grpo import FleetGRPO
from uav_search.grpo_stage2 import Study, read, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = read(args.source/'manifest.json')['spec']
    index = list(spec['held_out']).index('umbrella')
    study = Study(args.output, spec)
    original = study.held_out['umbrella']
    task = replace(original, cruise_z=-24., aircraft=tuple(
        replace(a, spawn_ned=(26, 80, 0)) if a.uav_id=='B' else a for a in original.aircraft))
    write_json(args.output/'override.json', dict(cruise_z=task.cruise_z, spawn_b=[26,80,0], layout='umbrella',
                                               source=str(args.source.resolve())))
    for seed in spec['seeds']:
        start = (index+seed) % len(study.modes)
        for mode in study.modes[start:]+study.modes[:start]:
            actor = FleetGRPO(task, seed)
            path = args.source/str(seed)/mode/'actor.pt'
            actor.load_state_dict(torch.load(path, weights_only=True))
            actor.eval()
            folder = args.output/str(seed)/mode/'eval'/'umbrella'
            study.collect(actor, task, folder, 900000+index, 0, spec['rounds'], True)


if __name__ == '__main__':
    main()
