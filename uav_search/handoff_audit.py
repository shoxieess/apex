"""Rebuild both decisions, interventions and GRPO checkpoints from trusted local stage-seven data."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from uav_search.action_branch import Flight, fingerprint
from uav_search.branch_audit import check, dump, suffix
from uav_search.chain_credit import distribution, impact
from uav_search.grpo_stage7 import (
    candidates,
    evaluate,
    initial_actor,
    load_episode,
    outcome,
    parent,
    read,
    scenario,
    update,
    write_json,
)

ROLES = ('sender', 'receiver')


def check_path(ep, tick, spec, folder, sensors):
    check([e['tick'] for e in ep.timeline] == list(range(tick, ep.result['ticks'])), folder)
    check(
        ep.result['ticks'] <= spec['steps']
        and ep.result['elapsed'] == spec['step_seconds'] * ep.result['ticks'],
        folder,
    )
    for e in ep.timeline:
        if 'sensors' not in e:
            check(ep.result['safety_violation'] and e is ep.timeline[-1], folder)
            continue
        for n, s in e['sensors'].items():
            err = e['waypoint_error_m'][n]
            check(max(s['body_m'], s['camera_m']) <= 0.15 and s['angle_deg'] <= 1.5 and err <= 2.5, folder)
            if not s['reused']:
                check(s['fresh_digest'] == s['input_digest'], folder)
            sensors.append(dict(**s, correction_m=err))


@torch.no_grad()
def verify_forks(folder, ep, trial, actor, spec):
    task, options, record = scenario(spec, 'train')
    f = Flight(task, options, None, actor, record['object_position'])
    f.sample_seed = ep.result['sample_seed']
    f.greedy = False
    f.ep_id = folder.name
    forks = torch.load(folder / 'forks.pt', weights_only=False)
    for role in ROLES:
        a = trial[role]
        fork = forks[role]
        check(a['tick'] == fork.tick and a['alternative'] != a['original'], folder)
        state, decisions, peers, _ = f.decide(fork.frames, fork.memory, fork.elapsed, fork.tick)
        check(
            torch.equal(state, fork.state) and fingerprint(state) == ep.timeline[fork.tick]['input_hash'],
            folder,
        )
        for n, d in decisions.items():
            check(d.action == fork.decisions[n].action == ep.steps[fork.tick].decisions[n].action, folder)
        n = a['uav']
        d = decisions[n]
        i = f.names.index(n)
        check(a['key'] == d.action_id and a['original'] == d.action and d.mask[a['alternative']], folder)
        logits = actor(state)[i]
        alt = max((k for k in np.flatnonzero(d.mask) if k != d.action), key=lambda k: float(logits[k]))
        if role == 'receiver':
            source = trial['sender']['key']
            check(source in peers[n], folder)
            minus, ds, _, _ = f.decide(fork.frames, fork.memory, fork.elapsed, fork.tick, source)
            check(
                torch.equal(minus, torch.load(folder / 'alternate_input.pt', weights_only=True)[d.action_id]),
                folder,
            )
            check(
                ds[n].action == trial['withdrawn_action'] and trial['flip'] == (ds[n].action != d.action),
                folder,
            )
            effect = impact(distribution(logits, d), distribution(actor(minus)[i], d), d.action)
            check(dict(source=source, **effect) == trial['edge'], folder)
            if trial['flip']:
                alt = ds[n].action
            idx = [d.action, int(alt)]
            check(
                trial['pair_delta'] == float(logits[idx].softmax(0)[0] - actor(minus)[i, idx].softmax(0)[0]),
                folder,
            )
        check(alt == a['alternative'], folder)
    f.platform.close()


def check_handoff(folder, ep, actor, spec, sensors):
    trial = ep.result['trial']
    scores = read(folder / 'scores.json')
    options = list(candidates(ep.timeline, scores, spec))
    if trial is None:
        check(not options or ep.result['safety_violation'], folder)
        return {}
    check(
        any(
            (s['id'], r['id'], edge) == (trial['sender']['key'], trial['receiver']['key'], trial['edge'])
            for s, r, edge in options
        ),
        folder,
    )
    verify_forks(folder, ep, trial, actor, spec)
    arms = {}
    for label in ('sender', 'receiver', 'sender_control', 'receiver_control', 'fresh'):
        arm = arms[label] = suffix(folder, label)
        role = 'receiver' if label.startswith('receiver') else 'sender'
        t = trial[role]['tick']
        check(
            arm.result['restore_error'] <= 1e-5
            and arm.timeline[0]['input_hash'] == ep.timeline[t]['input_hash'],
            folder,
        )
        check_path(arm, t, spec, folder, sensors)
        if label == 'fresh':
            check(not any(s['reused'] for e in arm.timeline for s in e.get('sensors', {}).values()), folder)
        if label.endswith('_control') and trial[role]['matched']:
            for e in arm.timeline:
                for n, s in e['sensors'].items():
                    check(
                        s['reused']
                        and s['input_digest'] == ep.timeline[e['tick']]['sensors'][n]['input_digest'],
                        folder,
                    )
    check(evaluate(ep, read(folder / 'pair.json'), arms, spec) == trial, folder)
    fresh = arms['fresh']
    mismatch = next(
        (
            e['tick']
            for e in fresh.timeline
            if e['tick'] < len(ep.timeline)
            and [(a['action'], a['end']) for a in e['actions']]
            != [(a['action'], a['end']) for a in ep.timeline[e['tick']]['actions']]
        ),
        None,
    )
    if trial['fresh_match']:
        failure = 'matched'
    elif mismatch is not None:
        failure = 'path'
    elif fresh.result['ticks'] != ep.result['ticks']:
        failure = 'stop'
    else:
        failure = 'localization'
    row = {
        'fresh_reason': failure,
        'fresh_first_divergence': mismatch,
        'fresh_ticks': fresh.result['ticks'],
        'main': outcome(ep.result),
        'ticks': ep.result['ticks'],
        'locator': (ep.result['confirmation'] or {}).get('uav'),
        'restore_error': max(a.result['restore_error'] for a in arms.values()),
        'delta': trial['edge']['delta'],
        'p': trial['edge']['p'],
        'without': trial['edge']['without'],
    }
    row.update({k: v for k, v in trial.items() if k not in (*ROLES, 'edge')})
    for role in ROLES:
        check(trial[role]['score'] == scores[trial[role]['key']], folder)
        row.update({f'{role}_{k}': v for k, v in trial[role].items()})
    return row


def summarize(pairs, episodes, credits, rounds, sensors):
    summary = {
        'rounds': rounds,
        'pairs': len(pairs),
        'actions': len(credits),
        'retries': sum(e['retries'] for e in episodes),
        'restore_max': max((p['restore_error'] for p in pairs), default=None),
    }
    for phase in ['train', 'eval']:
        summary[phase] = dict(Counter(e['result'] for e in episodes if e['phase'] == phase))
    for key in ('valid', 'intermediate', 'fresh_match', 'fresh_exact', 'flip', 'both_help', 'joint'):
        summary[key] = sum(p[key] for p in pairs)
    summary['fresh_outcome_match'] = sum(p['fresh_outcome'] == p['main'] for p in pairs)
    summary['both_success_effect'] = sum(
        all(p[role + '_success_effect'] == 1 for role in ROLES) for p in pairs
    )
    summary['fresh_replay'] = dict(Counter(p['fresh_reason'] for p in pairs))
    summary['truncated_before_response'] = sum(p['natural_response'] is None for p in pairs)
    summary['nonzero_pairs'] = sum(any(p[r + '_effect'] for r in ROLES) for p in pairs)
    summary['nonzero_on_fresh_match'] = sum(
        sum(p[r + '_effect'] != 0 for r in ROLES) for p in pairs if p['fresh_match']
    )
    summary['shared_actions'] = sum(c['shared'] != 0 for c in credits)
    for role in ROLES:
        effects = [p[role + '_effect'] for p in pairs if p[role + '_valid']]
        summary[role] = {
            'matched': sum(p[role + '_matched'] for p in pairs),
            'valid': len(effects),
            'helpful': sum(e > 0 for e in effects),
            'harmful': sum(e < 0 for e in effects),
            'flips': dict(Counter(p[role + '_success_effect'] for p in pairs if p[role + '_valid'])),
            'trained': sum(c['direct'] != 0 and c['role'] == role for c in credits),
        }
    if sensors:
        summary['sensors'] = {
            k: {'max': max(s[k] for s in sensors), 'median': float(np.median([s[k] for s in sensors]))}
            for k in ('correction_m', 'camera_m', 'body_m', 'angle_deg')
        }
        summary['views'] = len(sensors)
        summary['reused'] = sum(s['reused'] for s in sensors)
        summary['different_rgb'] = sum(s['fresh_digest'] != s['input_digest'] for s in sensors)
    return summary


def audit(root):
    manifest = read(root / 'manifest.json')
    spec = manifest['spec']
    pairs, episodes, credits, sensors = [], [], [], []
    rounds = 0
    links = 0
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
                check_path(ep, 0, spec, folder, sensors)
                row = check_handoff(folder, ep, actor, spec, sensors)
                if row:
                    pairs.append(dict(seed=seed, episode=folder.name, **row))
                episodes.append(
                    {
                        'seed': seed,
                        'episode': folder.name,
                        'phase': 'train',
                        'ticks': ep.result['ticks'],
                        'result': outcome(ep.result),
                        'error_m': ep.result['error_m'],
                        'retries': ep.result['retries'],
                    }
                )
            if not (group / 'checkpoint.pt').exists():
                break
            stats, rows = update(actor, spec, group, v)
            links += int(stats['links'] > 0)
            check(stats['links'] == sum(r['direct'] != 0 for r in rows), group)
            check(stats == read(group / 'update.json') and rows == read(group / 'credit.json'), group)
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
            check_path(ep, 0, spec, folder, sensors)
            check(ep.result['trial'] is None and not (folder / 'scores.json').exists(), folder)
            for step in ep.steps:
                logits = actor(step.state).detach()
                for i, d in enumerate(step.decisions.values()):
                    check(
                        int(logits[i].masked_fill(~torch.as_tensor(d.mask), -torch.inf).argmax()) == d.action,
                        folder,
                    )
            episodes.append(
                {
                    'seed': seed,
                    'episode': layout,
                    'phase': 'eval',
                    'ticks': ep.result['ticks'],
                    'result': outcome(ep.result),
                    'error_m': ep.result['error_m'],
                    'retries': ep.result['retries'],
                }
            )
    summary = summarize(pairs, episodes, credits, rounds, sensors)
    summary['rounds_with_feedback'] = links
    summary['complete'] = rounds == spec['rounds'] * len(spec['seeds']) and len(episodes) == len(
        spec['seeds']
    ) * (spec['group_size'] * spec['rounds'] + len(spec['held_out']))
    dump(root / 'pairs.csv', pairs)
    dump(root / 'episodes.csv', episodes)
    dump(root / 'actions.csv', credits)
    write_json(root / 'audit.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    audit(parser.parse_args().root)
