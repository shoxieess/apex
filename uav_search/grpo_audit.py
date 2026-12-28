"""Replay only trusted local study files and compare teacher scores on identical actions."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from uav_search.fleet_grpo import FleetGRPO
from uav_search.grpo_stage2 import layouts, read, write_json
from uav_search.fleet_contracts import TaskAssignment
from uav_search.grpo_report import report


def evidence_audit(root, spec):
    rows = []
    for seed in spec['seeds']:
        run = root/str(seed)/'improved'
        for version in range(spec['rounds']):
            group = run/f'group-{version}' if version else run.parent/'initial'
            source = run if version else run.parent/'bailian'
            raw_scores = [a['score'] for a in read(source/f'scores-{version}.json') if a['status']=='ok']
            raw_mean = mean(raw_scores) if raw_scores else None
            update = read(run/f'update-{version}.json')
            calibrated_mean = update['score_mean']
            for item in read(run/f'reliability-{version}.json'):
                if not item:
                    continue
                result = read(group/item['episode']/'metrics.json')
                for action in item['adjustments']:
                    def contribution(value, center):
                        return spec['teacher_weight']*(value-center) if value is not None and center is not None else 0.
                    rows.append(dict(seed=seed, version=version,
                                     raw_term=contribution(action['raw'], raw_mean) if len(raw_scores)>=4 else 0.,
                                     calibrated_term=contribution(action['calibrated'], calibrated_mean)
                                     if update['teacher_applied'] else 0.,
                                     correct=result['correct_localization'],
                                     error_m=result['error_m'], reliability=item['reliability'], **action))
    with (root/'credit.csv').open('w', newline='') as f:
        if rows:
            output = csv.DictWriter(f, fieldnames=list(rows[0]))
            output.writeheader()
            output.writerows(rows)
    summary = {}
    for correct in [True, False]:
        subset = [r for r in rows if r['correct']==correct and r['calibrated'] is not None]
        if subset:
            summary['correct' if correct else 'wrong'] = dict(
                n=len(subset), raw=mean(r['raw'] for r in subset),
                calibrated=mean(r['calibrated'] for r in subset),
                raw_term=mean(r['raw_term'] for r in subset),
                calibrated_term=mean(r['calibrated_term'] for r in subset),
                raw_positive=sum(r['raw_term'] > 0 for r in subset),
                calibrated_positive=sum(r['calibrated_term'] > 0 for r in subset),
                raw_high=sum(r['raw'] >= .8 for r in subset),
                calibrated_high=sum(r['calibrated'] >= .8 for r in subset))
    return summary


@torch.no_grad()
def audit(root):
    manifest = read(root/'manifest.json')
    spec = manifest['spec']
    source = root
    tasks = layouts(TaskAssignment.from_dict(manifest['train']), spec['held_out'], manifest['new_tasks'])
    if (root/'override.json').exists():
        from dataclasses import replace
        override = read(root/'override.json')
        source = Path(override['source'])
        original = tasks[override['layout']]
        tasks = {override['layout']:replace(original, cruise_z=override['cruise_z'], aircraft=tuple(
            replace(a, spawn_ned=tuple(override['spawn_b'])) if a.uav_id=='B' else a for a in original.aircraft))}
    report(root)
    with (root/'evaluation.csv').open() as f:
        data = list(csv.DictReader(f))
    checks = {}
    for mode in manifest['modes']:
        rows = [r for r in data if r['mode']==mode]
        counts = defaultdict(int)
        for seed in spec['seeds']:
            for name, task in tasks.items():
                d = root/str(seed)/mode/'eval'/name
                if not (d/'metrics.json').exists():
                    continue
                actor = FleetGRPO(task, seed)
                actor.load_state_dict(torch.load(source/str(seed)/mode/'actor.pt',weights_only=True))
                vehicles = read(d/'simulator_settings.json')['Vehicles']
                if not all(tuple(vehicles[a.vehicle_name][x] for x in 'XYZ') == a.spawn_ned for a in task.aircraft):
                    raise ValueError(f'Incorrect starting positions for {d}')
                for step in torch.load(d/'steps.pt',weights_only=False):
                    logits = actor(step.state)
                    for i, decision in enumerate(step.decisions.values()):
                        if decision is None:
                            continue
                        greedy = logits[i].masked_fill(~torch.as_tensor(decision.mask),-torch.inf).argmax().item()
                        if greedy != decision.action:
                            raise ValueError(f'Checkpoint replay mismatch in {d}')
                        counts['actions'] += 1
        def rates(key, value):
            subset = [r for r in rows if r[key]==str(value)]
            return dict(n=len(subset), success=sum(r['success']=='True' for r in subset),
                        wrong=sum(r['false_localization']=='True' for r in subset))
        checks[mode] = dict(replayed=counts['actions'],
            layouts={n:rates('layout', n) for n in tasks},
            seeds={n:rates('seed', n) for n in spec['seeds']},
            sensitivity={m:sum(bool(r['error_m']) and float(r['error_m'])<=m
                               and float(r['capped_seconds'])<=spec['seconds'] for r in rows) for m in [5,10,15]})
    if source == root:
        checks['credit'] = evidence_audit(root,spec)
    write_json(root/'audit.json',checks)
    return checks


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    print(audit(parser.parse_args().root))
