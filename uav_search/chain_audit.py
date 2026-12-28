"""Replay trusted local map-credit checkpoints, audit individual credit and paired interventions."""

import argparse
import csv
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch

from uav_search.chain_credit import trace
from uav_search.fleet_contracts import TaskAssignment
from uav_search.fleet_grpo import FleetGRPO
from uav_search.grpo_report import episode_row, report, summarize
from uav_search.grpo_stage2 import layouts, read
from uav_search.train_fleet import Episode, write_json


def save(root, name, rows):
    with (root / f'{name}.csv').open('w', newline='') as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def describe(rows):
    return {
        'n': len(rows),
        'flips': sum(e['best'] != e['alt'] for e in rows),
        'changed': sum(e['tv'] > 1e-6 for e in rows),
        'mean_tv': mean(e['tv'] for e in rows) if rows else None,
        'mean_abs_delta': mean(abs(e['delta']) for e in rows) if rows else None,
    }


def score_summary(rows):
    if not rows:
        return {'n': 0}
    return {
        'n': len(rows),
        'mean_score': mean(r['score'] for r in rows),
        'high': sum(r['score'] >= 0.8 for r in rows),
        'positive': sum(r['teacher_term'] > 0 for r in rows),
    }


def role(key, pair):
    if pair:
        if key == pair['sources'][0]:
            return 'source'
        if key == pair['sources'][1]:
            return 'verification'
        if key in pair['responses']:
            return 'intermediate'
    return 'other'


def first_divergence(normal, hidden):
    # Match UAV and tick explicitly. A different stopping time alone is not an action change.
    def decisions(events):
        return {(e['sim_tick'], e['uav_id']): e['action'] for e in events if e['event'] == 'decision'}

    a, b = decisions(normal), decisions(hidden)
    return min((key[0] for key in a.keys() & b.keys() if a[key] != b[key]), default=None)


def episode(folder):
    return Episode(
        torch.load(folder / 'steps.pt', weights_only=False),
        read(folder / 'trajectory.json'),
        0.0,
        read(folder / 'metrics.json'),
    )


def check_trace(actor, task, options, ep, folder, seed, phase, impacts, edges):
    if hasattr(actor, 'gain'):
        from uav_search.grpo_stage5 import build

        graph, alt = build(actor, task, options, ep)
    else:
        graph, alt = trace(actor, task, options.candidate_max_age_s, ep), {}
    if graph != read(folder / 'chain.json'):
        raise ValueError(f'Chain replay mismatch in {folder}')
    tag = {'seed': seed, 'phase': phase, 'episode': folder.name, 'correct': ep.result['correct_localization']}
    pair = graph['geometric_pair']
    for e in graph['cross_uav']:
        in_chain = bool(pair and e['evidence'] == pair['pair'][0] and e['response'] in pair['responses'])
        edges.append(dict(**tag, **e, in_chain=in_chain, role=role(e['response'], pair)))
    for e in graph['remove_all_peers']:
        impacts.append(dict(**tag, **e))
    return graph, alt


def verify_greedy(actor, task, folder, ep, intervention):
    vehicles = read(folder / 'simulator_settings.json')['Vehicles']
    if any(tuple(vehicles[a.vehicle_name][x] for x in 'XYZ') != a.spawn_ned for a in task.aircraft):
        raise ValueError(f'Wrong starting positions in {folder}')
    if ep.result['hide_peer_interest'] != intervention:
        raise ValueError('Wrong intervention')
    if intervention and any(r.get('visible_peer_evidence_ids') for r in ep.timeline):
        raise ValueError('Peer evidence leaked')
    count = 0
    for step in ep.steps:
        for i, d in enumerate(step.decisions.values()):
            if d is not None:
                x = step.state[i] if intervention else step.state
                logits = actor(x)[i].masked_fill(~torch.as_tensor(d.mask), -torch.inf)
                if int(logits.argmax()) != d.action:
                    raise ValueError(f'Greedy replay mismatch in {folder}')
                count += 1
    return count


@torch.no_grad()
def audit(root):
    manifest = read(root / 'manifest.json')
    if manifest['modes'] != ['chain'] or manifest['appearance'] != 'detector':
        raise ValueError('Expected detector-only chain study')
    summary = report(root)
    spec = manifest['spec']
    options = SimpleNamespace(**manifest['options'])
    directional = manifest.get('policy') == 'directional'
    if directional:
        from uav_search.grpo_stage5 import Credit, DirectionalGRPO, initial_actor
    train = TaskAssignment.from_dict(manifest['train'])
    tasks = layouts(train, spec['held_out'], manifest['new_tasks'])
    credit, edges, impacts, pairs, masked, normal, training = [], [], [], [], [], [], []
    replayed = 0
    for seed in spec['seeds']:
        run = root / str(seed) / 'chain'
        actor = initial_actor(train, seed, spec) if directional else FleetGRPO(train, seed)
        for version in range(spec['rounds']):
            checkpoint = run / f'round-{version}.pt'
            if not checkpoint.exists():
                break
            group = run / f'group-{version}' if version else run.parent / 'initial'
            scores = {
                r['action_id']: r['score']
                for r in read(run / f'scores-{version}.json')
                if r['status'] == 'ok'
            }
            update = read(run / f'update-{version}.json')
            if (
                len(scores) != update['teacher_applied']
                or abs(mean(scores.values()) - update['score_mean']) > 1e-7
            ):
                raise ValueError('Mismatch in applied credit')
            batch, graphs, alts = [], [], []
            records = {r['action']: r for r in read(run / f'credit-{version}.json')} if directional else {}
            for i in range(spec['group_size']):
                folder = group / f'g{version}-e{i}'
                ep = episode(folder)
                training.append(episode_row(folder, seed, 'chain', '', spec, manifest['reference']))
                graph, alt = check_trace(actor, train, options, ep, folder, seed, 'train', impacts, edges)
                batch.append(ep)
                graphs.append(graph)
                alts.append(alt)
                pair = graph['geometric_pair']
                for action, cf in zip(graph['actions'], graph['remove_all_peers'], strict=True):
                    key = action['id']
                    if key not in scores:
                        continue
                    term = spec['teacher_weight'] * (scores[key] - update['score_mean'])
                    if directional:
                        term = records[key]['term']
                    credit.append(
                        {
                            'dependency': records[key]['dependency'] if directional else 0.0,
                            'seed': seed,
                            'episode': folder.name,
                            'action': key,
                            'role': role(key, pair),
                            'confirmed': bool(pair),
                            'correct': ep.result['correct_localization'],
                            'forced': action['forced'],
                            'score': scores[key],
                            'teacher_term': term,
                            'team': update['team'][i],
                            'advantage': update['team'][i] + term,
                            'delta': cf['delta'],
                            'tv': cf['tv'],
                            'flip': cf['best'] != cf['alt'],
                        }
                    )
            saved = torch.load(checkpoint, weights_only=True)['actor']
            target = Credit(batch, graphs, alts, scores, spec) if directional else None
            if directional and target.records != list(records.values()):
                raise ValueError('Credit replay mismatch')
            with torch.enable_grad():
                actor.update(batch, scores, spec['teacher_weight'], spec['seconds'], credit=target)
            if not all(torch.equal(t, saved[k]) for k, t in actor.state_dict().items()):
                raise ValueError(f'Optimizer replay mismatch at {checkpoint}')
        if not (run / 'actor.pt').exists():
            continue
        final = torch.load(run / 'actor.pt', weights_only=True)
        if not all(torch.equal(t, final[k]) for k, t in actor.state_dict().items()):
            raise ValueError('Final actor differs from last update')
        for name, task in tasks.items():
            actor = (
                DirectionalGRPO(task, seed, spec['direction_lr']) if directional else FleetGRPO(task, seed)
            )
            actor.load_state_dict(final)
            rows, timelines = [], []
            for test, output in [('eval', normal), ('intervention', masked)]:
                folder = run / test / name
                if not (folder / 'metrics.json').exists():
                    continue
                ep = episode(folder)
                target = manifest['new_tasks'].get(name, manifest['reference'])
                ref = dict(manifest['reference'], position_ned=target['position_ned'])
                row = episode_row(folder, seed, test, name, spec, ref)
                output.append(row)
                rows.append(row)
                timelines.append(ep.timeline)
                replayed += verify_greedy(actor, task, folder, ep, test == 'intervention')
                if test == 'eval':
                    check_trace(actor, task, options, ep, folder, seed, test, impacts, edges)
            if len(rows) == 2:
                a, b = rows
                pairs.append(
                    {
                        'seed': seed,
                        'layout': name,
                        'normal': a['success'],
                        'hidden': b['success'],
                        'first_divergence': first_divergence(*timelines),
                        'normal_ticks': a['ticks'],
                        'hidden_ticks': b['ticks'],
                        'wrong': a['false_localization'],
                        'hidden_wrong': b['false_localization'],
                        'same_actions': a['actions'] == b['actions'],
                        'normal_actions': a['actions'],
                        'hidden_actions': b['actions'],
                    }
                )
    if len(credit) != summary['teacher_applied'] or any(
        r['vision_calls'] for r in normal + masked + training
    ):
        raise ValueError('Invalid teacher or visual calls')
    for key, rows in [
        ('credit', credit),
        ('edges', edges),
        ('impacts', impacts),
        ('pairs', pairs),
        ('intervention', masked),
    ]:
        save(root, key, rows)
    summary.update(
        complete=summary['complete'] and (directional or len(pairs) == len(normal)),
        greedy_replay=replayed,
        training=summarize(training) if training else {},
        intervention=summarize(masked) if masked else {},
        paired_intervention={
            'n': len(pairs),
            'same_actions': sum(r['same_actions'] for r in pairs),
            'changed_action': sum(r['first_divergence'] is not None for r in pairs),
            'normal_only': sum(r['normal'] and not r['hidden'] for r in pairs),
            'hidden_only': sum(r['hidden'] and not r['normal'] for r in pairs),
        },
        by_layout={
            name: summarize([r for r in normal if r['layout'] == name])
            for name in tasks
            if any(r['layout'] == name for r in normal)
        },
        single_evidence={p: describe([r for r in edges if r['phase'] == p]) for p in ('train', 'eval')},
        all_peer_evidence={p: describe([r for r in impacts if r['phase'] == p]) for p in ('train', 'eval')},
        by_role={
            key: score_summary([r for r in credit if r['role'] == key])
            for key in ('source', 'verification', 'intermediate', 'other')
        },
        grounding={
            key: score_summary(
                [r for r in credit if r['role'] in ('source', 'verification') and r['correct'] == correct]
            )
            for key, correct in [('correct', True), ('wrong', False)]
        },
    )
    summary['final_evidence'] = {
        phase: describe([e for e in edges if e['phase'] == phase and e['in_chain']])
        for phase in ('train', 'eval')
    }
    summary['episodes_with_policy_flip'] = {
        phase: len(
            {(e['seed'], e['episode']) for e in impacts if e['phase'] == phase and e['best'] != e['alt']}
        )
        for phase in ('train', 'eval')
    }
    if directional:
        summary.pop('paired_intervention')
        summary.pop('intervention')
        summary['dependency_links'] = {
            key: sum(r['dependency'] != 0 and r['role'] == key for r in credit)
            for key in ('intermediate', 'verification')
        }
        summary['dependency_positive'] = sum(r['dependency'] > 0 for r in credit)
        summary['dependency_negative'] = sum(r['dependency'] < 0 for r in credit)
    write_json(root / 'chain_audit.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    torch.set_num_threads(2)
    print(audit(parser.parse_args().root))
