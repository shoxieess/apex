"""Audit completed rounds and compare matched AirSim evaluations."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def paired(rows, control, treatment='bailian'):
    pairs = {(r['seed'], r['layout'], r['mode']): r for r in rows}
    results = []
    for r in rows:
        if r['mode'] != treatment:
            continue
        other = pairs.get((r['seed'], r['layout'], control))
        if other:
            results.append((r, other))
    if not results:
        return {}
    diff = [int(a['success']) - int(b['success']) for a, b in results]
    return dict(n=len(diff), wins=diff.count(1), ties=diff.count(0), losses=diff.count(-1),
                difference_pp=100*mean(diff),
                capped_seconds_delta=mean(a['capped_seconds'] - b['capped_seconds'] for a, b in results),
                same_actions=sum(a['actions'] == b['actions'] for a, b in results))


def summarize(rows):
    return dict(n=len(rows), successes=sum(r['success'] for r in rows),
                success_rate=mean(r['success'] for r in rows),
                capped_seconds=mean(r['capped_seconds'] for r in rows),
                before_appearance_success=sum(r['first_correct'] for r in rows),
                before_appearance_false=sum(r['first_wrong'] for r in rows),
                vision_errors=sum(r['vision_errors'] for r in rows),
                vision_calls=sum(r['vision_calls'] for r in rows),
                false_localizations=sum(r['false_localization'] for r in rows),
                sensor_aborts=sum(r['sensor_abort'] for r in rows),
                safety_events=sum(r['violation'] for r in rows),
                peer_matches=sum(r['peer_matches'] for r in rows),
                repeated_views=sum(r['repeated'] for r in rows),
                ticks=sum(r['ticks'] for r in rows))


def episode_row(path, seed, mode, layout, spec, reference):
    tolerance = reference['max_distance_m']
    m = read(path/'metrics.json')
    first = m.get('first_pair')
    if 'first_pair' not in m and m['confirmation']:
        first = dict(m['confirmation'], seconds=m['confirmation_seconds'])
    error = math.dist(first['point_ned'], reference['position_ned']) if first else None
    events = read(path/'trajectory.json')
    actions = [e for e in events if e['event'] == 'decision' and e['action'] is not None]
    feedback = [e for e in events if e['event'] == 'action_feedback' and e['action_id']]
    if not (len(actions) == len(feedback) == m['attempted_decisions']
            and 0 < m['ticks'] <= spec['steps']
            and all(e['action_mask'][e['action']] for e in actions)
            and {e['action_id'] for e in actions} == {e['action_id'] for e in feedback}):
        raise ValueError(f'Invalid action log in {path}')
    if layout and (m['version'] != spec['rounds'] or m['env_seed'] != 900000+list(spec['held_out']).index(layout)):
        raise ValueError(f'Unmatched evaluation conditions in {path}')
    return dict(seed=seed, mode=mode, layout=layout, episode=path.name, version=m['version'],
                error_m=m['error_m'], first_error=error,
                first_correct=bool(first and error <= tolerance and first['seconds'] <= spec['seconds']),
                first_wrong=bool(first and error > tolerance),
                vision_calls=sum(e['event']=='appearance_check' for e in events),
                vision_errors=sum(bool(e.get('unavailable')) for e in events if e['event']=='appearance_check'),
                success=m['correct_localization'], capped_seconds=m['capped_seconds'],
                sensor_abort=bool(m.get('sensor_abort')), violation=bool(m['safety_violation']), ticks=m['ticks'], repeated=m['repeated_searches'],
                false_localization=m['confirmation'] is not None and m['error_m'] > tolerance,
                peer_matches=sum(bool(e.get('peer_matches')) for e in feedback),
                actions=''.join(str(e['action']) for e in actions))


def report(root):
    manifest = read(root/'manifest.json')
    spec = manifest['spec']
    reference = manifest['reference']
    modes = manifest['modes']
    treatment = modes[-1]
    variant = read(root/'override.json') if (root/'override.json').exists() else None
    rows, train, rounds = [], [], []
    for seed in spec['seeds']:
        base = root/str(seed)
        for mode in modes:
            run = base/mode
            for version in range(0 if variant else spec['rounds']):
                if not (run/f'round-{version}.pt').exists():
                    continue
                update = read(run/f'update-{version}.json')
                group = base/'initial' if not version else run/f'group-{version}'
                batch = [episode_row(group/f'g{version}-e{i}', seed, mode, '', spec, reference)
                         for i in range(spec['group_size'])]
                if update['replay_error'] > 1e-5 or update['actions'] != sum(len(e['actions']) for e in batch):
                    raise ValueError(f'Inconsistent update in {run}, {version}')
                train.extend(batch)
                rounds.append(dict(seed=seed, mode=mode, version=version, **update))
            for name in spec['held_out']:
                folder = run/'eval'/name
                if (folder/'metrics.json').exists():
                    target = manifest.get('new_tasks', {}).get(name, reference)
                    rows.append(episode_row(folder, seed, mode, name, spec,
                                            dict(reference, position_ned=target['position_ned'])))
    for filename, items in [('evaluation', rows), ('training', train), ('rounds', rounds)]:
        if items:
            with (root/f'{filename}.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(items[0]))
                writer.writeheader()
                writer.writerows(items)
    scored = [r for r in rounds if r['mode']==treatment]
    expected = len(modes)*len(spec['seeds'])
    complete = (len(rows) == expected if variant else
                len(rows) == expected*len(spec['held_out']) and len(rounds) == expected*spec['rounds'])
    summary = dict(complete=complete,
                   physical_episodes=len(list(root.glob('**/metrics.json'))),
                   rounds=len(rounds), evaluations=len(rows),
                   teacher_applied=sum(r['teacher_applied'] for r in scored),
                   teacher_actions=sum(r['actions'] for r in scored),
                   zero_variance_groups=sum(r['reward_variance']==0 for r in rounds),
                   evaluation={mode:summarize([r for r in rows if r['mode']==mode])
                               for mode in modes if any(r['mode']==mode for r in rows)},
                   paired_without_aborts={mode:paired([r for r in rows if not r['sensor_abort']],mode,treatment)
                                          for mode in modes[:-1]},
                   paired={mode:paired(rows,mode,treatment) for mode in modes[:-1]})
    (root/'comparison.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2))
