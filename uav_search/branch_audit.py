"""Audit trusted local save points, actual AirSim suffixes and stage-six GRPO updates."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path

import torch

from uav_search.action_branch import choose, fingerprint, vector
from uav_search.grpo_stage6 import (
    gain,
    initial_actor,
    load_episode,
    outcome,
    parent,
    read,
    update,
    valid_pair,
    verified_effect,
    write_json,
)
from uav_search.train_fleet import Episode


def check(condition, message):
    if not condition:
        raise ValueError(message)


def suffix(folder, key):
    data = read(folder / f'{key}.json')
    return Episode([], data['timeline'], 0.0, data['metrics'])


def check_branch(folder, ep, scores, spec):
    trial = ep.result['trial']
    chosen = choose(ep.timeline, scores, spec['min_score'])
    if not trial:
        check(not chosen or ep.result['safety_violation'], folder)
        return {}
    fork = torch.load(folder / 'fork.pt', weights_only=False)
    info = read(folder / 'fork.json')
    check(trial['key'] == chosen['id'] == info['selected'], folder)
    tick = info['tick']
    check(0 < tick < len(ep.steps) - 1 and tick == fork.tick, folder)
    check(fingerprint(fork.state) == info['input_hash'] == ep.timeline[tick]['input_hash'], folder)
    check(all(vector(k).tolist() == info['kinematics'][n] for n, k in fork.kinematics.items()), folder)
    if trial.get('reason') == 'collision':
        return {'valid': False, 'reason': 'collision'}
    replay, changed = suffix(folder, 'replay'), suffix(folder, 'changed')
    for test, run in [('replay', replay), ('changed', changed)]:
        check(
            run.result['restore_error'] <= 1e-5 and run.timeline[0]['input_hash'] == info['input_hash'],
            folder,
        )
        check([e['tick'] for e in run.timeline] == list(range(tick, run.result['ticks'])), folder)
        check(run.result['ticks'] <= spec['steps'], folder)
        for a in run.timeline[0]['actions']:
            action = (
                info['alternative']
                if test == 'changed' and a['id'] == chosen['id']
                else fork.decisions[a['uav']].action
            )
            check(action == a['action'] and action in a['legal'], folder)
    check(
        info['alternative'] != chosen['action'] and trial['valid'] == valid_pair(ep, replay, changed), folder
    )
    effect = (
        gain(replay.result, spec['steps']) - gain(changed.result, spec['steps']) if trial['valid'] else 0.0
    )
    check(effect == trial['effect'], folder)
    return {
        'valid': trial['valid'],
        'key': trial['key'],
        'score': trial['score'],
        'original': trial['original'],
        'alternative': trial['alternative'],
        'peer': trial['source'],
        'replay': outcome(replay.result),
        'changed': outcome(changed.result),
        'replay_ticks': replay.result['ticks'],
        'changed_ticks': changed.result['ticks'],
        'blocked': trial['replacement_blocked'],
        'position_error': replay.result['error_m'],
        'changed_error': changed.result['error_m'],
        'restore_error': max(replay.result['restore_error'], changed.result['restore_error']),
        'effect': verified_effect(trial),
    }


def dump(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def consistency(folder, ep):
    trial = ep.result['trial']
    path = folder / 'repeat' / 'result.json'
    if not path.exists():
        return None
    runs = read(path)
    if 'replay' not in runs or 'changed' not in runs:
        return {'key': trial['key'], 'eligible': False, 'reason': 'collision', 'signed': 0}
    factual = suffix(folder, 'replay')
    replacement = suffix(folder, 'changed')
    replay = Episode([], runs['replay']['timeline'], 0.0, runs['replay']['metrics'])
    changed = Episode([], runs['changed']['timeline'], 0.0, runs['changed']['metrics'])
    tick = trial['tick']
    decision = ep.timeline[tick]
    executed = True
    for run, alter in [(factual, False), (replacement, True), (replay, False), (changed, True)]:
        first = run.timeline[0]
        check(first['input_hash'] == decision['input_hash'] and run.result['restore_error'] <= 1e-5, folder)
        check(first['tick'] == tick, folder)
        for a, b in zip(first['actions'], decision['actions'], strict=True):
            expected = trial['alternative'] if alter and a['id'] == trial['key'] else b['action']
            check(a['action'] == expected and a['id'] == b['id'], folder)
            if a['id'] == trial['key'] and a['blocked']:
                executed = False
    controls = [outcome(e.result) for e in (ep, factual, replay)]
    alternatives = [outcome(e.result) for e in (replacement, changed)]
    stable = (
        len(set(controls)) == 1 and len(set(alternatives)) == 1 and 'collision' not in controls + alternatives
    )
    signed = (int(controls[0] == 'success') - int(alternatives[0] == 'success')) if stable and executed else 0
    return {
        'key': trial['key'],
        'main': controls[0],
        'replay': controls[1],
        'replay2': controls[2],
        'alternative': alternatives[0],
        'alternative2': alternatives[1],
        'executed': executed,
        'stable': stable,
        'eligible': stable and executed,
        'signed': signed,
        'exact_replay2': valid_pair(ep, replay, changed),
        'replay2_ticks': replay.result['ticks'],
        'changed2_ticks': changed.result['ticks'],
        'retries': runs['retries'],
        'max_error': max(replay.result['restore_error'], changed.result['restore_error']),
    }


def audit(root):
    manifest = read(root / 'manifest.json')
    spec = manifest['spec']
    trials, episodes, credits, repeated = [], [], [], []
    rounds, greedy = 0, 0
    for seed in spec['seeds']:
        base = root / str(seed)
        check(
            hashlib.sha256(parent(spec, seed).read_bytes()).hexdigest() == manifest['parent'][str(seed)], base
        )
        actor = initial_actor(spec, seed)
        for v in range(spec['rounds']):
            group = base / f'group-{v}'
            for i in range(spec['group_size']):
                folder = group / f'g{v}-e{i}'
                if not (folder / 'metrics.json').exists():
                    continue
                ep = load_episode(folder)
                selected = check_branch(folder, ep, read(folder / 'scores.json'), spec)
                if selected:
                    trials.append(dict(seed=seed, episode=folder.name, **selected))
                    row = consistency(folder, ep)
                    if row:
                        repeated.append(dict(seed=seed, episode=folder.name, **row))
                episodes.append(
                    {
                        'seed': seed,
                        'episode': folder.name,
                        'phase': 'train',
                        'ticks': len(ep.steps),
                        'result': outcome(ep.result),
                        'error': ep.result['error_m'],
                        'retries': ep.result['retries'],
                    }
                )
            if not (group / 'checkpoint.pt').exists():
                break
            stats, rows = update(actor, spec, group, v)
            recorded = read(group / 'credit.json')
            check(stats == read(group / 'update.json') and rows == recorded, group)
            saved = torch.load(group / 'checkpoint.pt', weights_only=True)
            check(all(torch.equal(t, saved['actor'][k]) for k, t in actor.state_dict().items()), group)
            credits.extend(dict(seed=seed, **r) for r in rows)
            rounds += 1
        if not (base / 'actor.pt').exists():
            continue
        final = torch.load(base / 'actor.pt', weights_only=True)
        check(all(torch.equal(t, final[k]) for k, t in actor.state_dict().items()), base)
        for layout in spec['held_out']:
            folder = base / 'eval' / layout
            if not (folder / 'metrics.json').exists():
                continue
            ep = load_episode(folder)
            check(ep.result['trial'] is None and not (folder / 'scores.json').exists(), folder)
            for step in ep.steps:
                logits = actor(step.state).detach()
                for i, d in enumerate(step.decisions.values()):
                    check(
                        int(logits[i].masked_fill(~torch.as_tensor(d.mask), -torch.inf).argmax()) == d.action,
                        folder,
                    )
                    greedy += 1
            episodes.append(
                {
                    'seed': seed,
                    'episode': folder.name,
                    'phase': 'eval',
                    'ticks': len(ep.steps),
                    'result': outcome(ep.result),
                    'error': ep.result['error_m'],
                    'retries': ep.result['retries'],
                }
            )
    dump(root / 'repeat.csv', repeated)
    dump(root / 'actions.csv', credits)
    dump(root / 'trials.csv', trials)
    dump(root / 'episodes.csv', episodes)
    valid = [t for t in trials if t['valid'] and not t.get('blocked')]
    summary = {
        'complete': rounds == len(spec['seeds']) * spec['rounds']
        and sum(r['phase'] == 'eval' for r in episodes) == len(spec['held_out']) * len(spec['seeds']),
        'updates': rounds,
        'teacher_actions': len(credits),
        'greedy_actions': greedy,
        'train': dict(Counter(r['result'] for r in episodes if r['phase'] == 'train')),
        'evaluation': dict(Counter(r['result'] for r in episodes if r['phase'] == 'eval')),
        'selected': len(trials),
        'usable': len(valid),
        'outcomes': dict(Counter(t['replay'] + '->' + t['changed'] for t in valid)),
        'nonzero': sum(t['effect'] != 0 for t in valid),
        'peer_terms': sum(r['branch'] != 0 and r['role'] == 'peer_source' for r in credits),
        'tested_terms': sum(r['branch'] != 0 and r['role'] == 'tested' for r in credits),
        'max_restore_error': max((t.get('restore_error', 0.0) for t in trials), default=0.0),
    }
    summary['repeat'] = {
        'n': len(repeated),
        'eligible': sum(r['eligible'] for r in repeated),
        'consistent_effects': sum(r['signed'] != 0 for r in repeated),
        'max_error': max((r.get('max_error', 0) for r in repeated), default=0.0),
    }
    write_json(root / 'audit.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    print(audit(parser.parse_args().root))
