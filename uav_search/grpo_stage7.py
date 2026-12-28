"""Two separate, paired AirSim interventions on a post-flight map handoff."""

import argparse
import asyncio
import hashlib
import os
from dataclasses import replace
from pathlib import Path

import torch

from uav_search import config
from uav_search.action_branch import BranchTeacher
from uav_search.apex_branch_map import ApexInference
from uav_search.fleet_airsim import configure_scene
from uav_search.grpo_stage2 import read
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.grpo_stage6 import (
    BranchCredit,
    load_episode,
    outcome,
    scenario,
    score,
    valid_pair,
)
from uav_search.train_fleet import launch_episode, write_json
from uav_search.waypoint_branch import ViewBank, WaypointFlight


def parent(spec, seed):
    folder = config.ROOT / spec['continuation'] / str(seed)
    path = folder / 'feedback/actor.pt'
    return path if path.exists() else folder / 'actor.pt'


def initial_actor(spec, seed):
    actor = DirectionalGRPO(scenario(spec, 'train')[0], seed, spec['direction_lr'])
    actor.load_state_dict(torch.load(parent(spec, seed), weights_only=True))
    return actor


def candidates(events, scores, spec):
    eligible = {
        a['id']: a
        for e in events
        for a in e['actions']
        if not a['blocked'] and len(a['legal']) >= 2 and scores.get(a['id'], -1) >= spec['min_score']
    }
    for event in events:
        for key, edges in event['peer_effects'].items():
            r = eligible.get(key)
            for edge in edges:
                s = eligible.get(edge['source'])
                if (
                    s
                    and r
                    and s['uav'] != r['uav']
                    and s['tick'] < r['tick']
                    and s['id'] in r['visible_peer_sources']
                    and edge['delta'] >= spec['min_delta']
                ):
                    yield s, r, edge


@torch.no_grad()
def select_pair(flight, ep, scores, spec):
    if ep.result['safety_violation']:
        return None
    options = []
    for s, r, edge in candidates(ep.timeline, scores, spec):
        f = flight.forks[r['tick']]
        _, ds, _, _ = flight.decide(f.frames, f.memory, f.elapsed, f.tick, s['id'])
        removed = ds[r['uav']].action
        flip = removed != r['action']
        intermediate = f.tick < ep.result['ticks'] - 1
        priority = (flip, intermediate, edge['delta'] * scores[s['id']] * scores[r['id']])
        options.append((priority, s, r, edge, removed))
    if not options:
        return None
    (flip, intermediate, _), s, r, edge, removed = max(options, key=lambda x: x[0])
    trial = {
        'edge': edge,
        'withdrawn_action': removed,
        'flip': flip,
        'intermediate': intermediate,
        'candidates': len(options),
    }
    for role, a in [('sender', s), ('receiver', r)]:
        i = flight.names.index(a['uav'])
        f = flight.forks[a['tick']]
        logits = flight.controller(f.state)[i]
        choices = [k for k in a['legal'] if k != a['action']]
        alt = removed if role == 'receiver' and flip else max(choices, key=lambda k: float(logits[k]))
        trial[role] = {
            'key': a['id'],
            'uav': a['uav'],
            'tick': a['tick'],
            'original': a['action'],
            'alternative': alt,
            'score': scores[a['id']],
        }
        if role == 'receiver':
            minus = flight.controller(flight.alts[r['id'], s['id']])[i]
            # Conditional effect on a two-action choice. Neither untested actions
            # nor an observed change in probability imply a sampled action flip.
            idx = [a['action'], alt]
            trial['pair_delta'] = float(logits[idx].softmax(0)[0] - minus[idx].softmax(0)[0])
    return trial


def same_path(main, replay, tick):
    tail = main.timeline[tick:]
    return (
        len(tail) == len(replay.timeline)
        and valid_pair(main, replay, replay)
        and all(
            a['tick'] == b['tick']
            and a['input_hash'] == b['input_hash']
            and [(x['uav'], x['end'], x['blocked']) for x in a['actions']]
            == [(x['uav'], x['end'], x['blocked']) for x in b['actions']]
            for a, b in zip(tail, replay.timeline, strict=True)
        )
    )


def utility(m, spec):
    return (1 - 0.2 * m['ticks'] / spec['steps']) if m['correct_localization'] else 0.0


def evaluate(main, trial, arms, spec):
    s, r = trial['sender'], trial['receiver']
    fresh = arms['fresh']
    trial['fresh_match'] = valid_pair(main, fresh, fresh)
    trial['fresh_exact'] = same_path(main, fresh, s['tick'])
    trial['fresh_outcome'] = outcome(fresh.result)
    for role in ('sender', 'receiver'):
        a = trial[role]
        control = arms[role + '_control']
        changed = arms[role]
        first = changed.timeline[0]
        expected = {x['uav']: x['action'] for x in main.timeline[a['tick']]['actions']}
        expected[a['uav']] = a['alternative']
        if (
            first['tick'] != a['tick']
            or first['input_hash'] != main.timeline[a['tick']]['input_hash']
            or {x['uav']: x['action'] for x in first['actions']} != expected
        ):
            raise ValueError('Intervention is not isolated')
        matched = same_path(main, control, a['tick'])
        blocked = next(x['blocked'] for x in first['actions'] if x['uav'] == a['uav'])
        valid = bool(matched and not blocked and not changed.result['safety_violation'])
        effect = utility(control.result, spec) - utility(changed.result, spec) if valid else 0.0
        a.update(
            matched=matched,
            blocked=blocked,
            valid=valid,
            effect=effect,
            changed=outcome(changed.result),
            changed_ticks=changed.result['ticks'],
            success_effect=int(control.result['correct_localization'])
            - int(changed.result['correct_localization'])
            if valid
            else 0,
        )
    # The provider intervention may terminate before the recipient can act.
    response = next(
        (
            a
            for e in arms['sender'].timeline
            if e['tick'] == r['tick']
            for a in e['actions']
            if a['uav'] == r['uav']
        ),
        None,
    )
    trial['natural_response'] = response['action'] if response else None
    trial['valid'] = s['valid'] and r['valid']
    trial['both_help'] = s['effect'] > 0 and r['effect'] > 0
    trial['map_effect'] = r['effect'] * trial['pair_delta']
    trial['joint'] = bool(
        trial['both_help']
        and trial['flip']
        and response
        and not response['blocked']
        and response['action'] == trial['withdrawn_action']
        and main.result['confirmation']['uav'] == r['uav']
    )
    return trial


async def branch(flight, main, trial, spec, folder):
    s, r = trial['sender'], trial['receiver']
    arms = {}
    order = ['sender_control', 'sender', 'receiver_control', 'receiver']
    if flight.sample_seed % 2:
        order.reverse()
    for label in [*order, 'fresh']:
        a = r if label.startswith('receiver') else s
        change = (a['uav'], a['alternative']) if label in ('sender', 'receiver') else None
        if label == 'fresh':
            flight.detector = ViewBank(flight.primary_bank.base)
        ep = await flight.fly(None, flight.forks[a['tick']], change)
        arms[label] = ep
        write_json(folder / f'{label}.json', {'metrics': ep.result, 'timeline': ep.timeline})
        print(folder, label, ep.result['ticks'], outcome(ep.result), flush=True)
    return evaluate(main, trial, arms, spec)


async def execute(flight, teacher, folder, spec, env_seed, sample_seed):
    flight.sample_seed = sample_seed
    flight.greedy = teacher is None
    flight.ep_id = folder.name
    try:
        initial = await flight.start(env_seed)
        paired = folder / 'paired.pt'
        trial = None
        if paired.exists():
            # A simulator retry must keep the sampled trajectory, selected pair
            # and original sensor draws. Only repeat the physical suffixes.
            saved = torch.load(paired, weights_only=False)
            if saved['seeds'] != (env_seed, sample_seed):
                raise ValueError('Mismatched saved fork')
            main = saved['main']
            trial = read(folder / 'pair.json')
            bank = flight.primary_bank
            bank.frames, bank.responses, bank.segments = saved['views']
            forks = torch.load(folder / 'forks.pt', weights_only=False)
            flight.forks = {f.tick: f for f in forks.values()}
            print(folder, 'resuming paired flight', flush=True)
        else:
            main = await flight.fly(initial)
            print(folder, 'main', main.result['ticks'], outcome(main.result), flush=True)
            write_json(folder / 'trajectory.json', {'initial': flight.initial, 'timeline': main.timeline})
            torch.save(main.steps, folder / 'steps.pt')
            if teacher:
                public = [
                    {k: v for k, v in e.items() if k not in ('sensors', 'waypoint_error_m')}
                    for e in main.timeline
                ]
                scores = score(teacher, flight, replace(main, timeline=public))
                write_json(folder / 'scores.json', scores)
                trial = select_pair(flight, main, scores, spec)
                alt = {}
                if trial:
                    s, r = trial['sender'], trial['receiver']
                    alt[r['key']] = flight.alts[r['key'], s['key']]
                    write_json(folder / 'pair.json', trial)
                    torch.save(
                        {role: flight.forks[trial[role]['tick']] for role in ['sender', 'receiver']},
                        folder / 'forks.pt',
                    )
                torch.save(alt, folder / 'alternate_input.pt')
                if trial:
                    bank = flight.primary_bank
                    torch.save(
                        {
                            'main': main,
                            'seeds': (env_seed, sample_seed),
                            'views': (bank.frames, bank.responses, bank.segments),
                        },
                        paired.with_suffix('.tmp'),
                    )
                    paired.with_suffix('.tmp').replace(paired)
        if trial:
            trial = await branch(flight, main, trial, spec, folder)
        main.result.update(env_seed=env_seed, sample_seed=sample_seed, trial=trial)
        return main
    finally:
        await flight.close()


def collect(detector, actor, spec, folder, env_seed, sample_seed, teacher=None, layout='train'):
    folder.mkdir(exist_ok=True, parents=True)
    done = folder / 'metrics.json'
    if done.exists():
        ep = load_episode(folder)
        if (ep.result['env_seed'], ep.result['sample_seed']) != (env_seed, sample_seed):
            raise ValueError('Mismatched episode')
        return ep
    task, options, record = scenario(spec, layout)
    path = folder / 'simulator_settings.json'
    for attempt in range(4):
        port = 43901 + attempt
        os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(port))
        settings = configure_scene(read(config.ROOT / 'settings.json'), task, port)
        for cap in settings['CameraDefaults']['CaptureSettings']:
            cap.update(
                Width=512 if cap['ImageType'] == 0 else 256,
                Height=512 if cap['ImageType'] == 0 else 256,
                FOV_Degrees=90,
            )
        write_json(path, dict(settings, LocalHostIp='127.0.0.1'))
        try:
            with (folder / 'simulator.log').open('a') as log, launch_episode(path, log, record['map']):
                flight = WaypointFlight(
                    task, options, detector, actor, record['object_position'], spec['step_seconds']
                )
                ep = asyncio.run(execute(flight, teacher, folder, spec, env_seed, sample_seed))
            ep.result['retries'] = attempt
            write_json(folder / 'metrics.tmp', ep.result)
            (folder / 'metrics.tmp').replace(done)
            return ep
        except Exception as exc:
            print('Interrupted', folder, type(exc).__name__, str(exc)[:160], flush=True)
            if attempt == 3 or isinstance(exc, (ValueError, TypeError, AttributeError, KeyError)):
                raise


class HandoffCredit(BranchCredit):
    """A role is trained on its own intervention. Shared credit requires both and mediation."""

    def __init__(self, batch, scores, spec, alternates):
        self.terms, self.links, self.rows = {}, [], []
        self.weight = spec['dependency_weight']
        center = sum(scores.values()) / len(scores)
        for ep, alt in zip(batch, alternates, strict=True):
            t = ep.result['trial']
            roles = {t[k]['key']: k for k in ('sender', 'receiver')} if t else {}
            terminal = ep.timeline[-1].get('localization', {}).get('source')
            for step in ep.steps:
                for i, d in enumerate(step.decisions.values()):
                    key = d.action_id
                    if key not in scores:
                        continue
                    s = scores[key]
                    role = roles.get(key, 'ordinary')
                    base = spec['teacher_weight'] * (s - center)
                    if key == terminal and not ep.result['correct_localization']:
                        base = -spec['teacher_weight'] * s
                    direct = shared = 0.0
                    if key in roles:
                        base = 0.0
                        a = t[role]
                        if a['valid'] and a['effect']:
                            direct = a['effect'] * s
                            if t['joint']:
                                shared = (
                                    min(t[k]['effect'] * t[k]['score'] for k in ('sender', 'receiver')) / 2
                                )
                            # Dependence loss only if withdrawal explains the tested alternative.
                            removed = alt[key] if role == 'receiver' and t['flip'] else None
                            self.links.append((step, i, d, a['alternative'], direct + shared, removed))
                    term = base + spec['branch_weight'] * (direct + shared)
                    self.terms[key] = term
                    self.rows.append(
                        {
                            'action': key,
                            'role': role,
                            'score': s,
                            'teacher': base,
                            'direct': direct,
                            'shared': shared,
                            'term': term,
                        }
                    )


def update(actor, spec, group, v):
    folders = [group / f'g{v}-e{i}' for i in range(spec['group_size'])]
    batch = [load_episode(f) for f in folders]
    scores = {k: s for f in folders for k, s in read(f / 'scores.json').items()}
    expected = {
        d.action_id
        for ep in batch
        for step in ep.steps
        for n, d in step.decisions.items()
        if step.feedback[n]['teacher_eligible']
    }
    if scores.keys() != expected or len(scores) < 4:
        raise ValueError('Incomplete score group')
    alternates = [torch.load(f / 'alternate_input.pt', weights_only=True) for f in folders]
    credit = HandoffCredit(batch, scores, spec, alternates)
    stats = actor.update(batch, scores, spec['teacher_weight'], spec['seconds'], credit=credit)
    stats.update(links=len(credit.links), direction_gain=actor.gain.item())
    return stats, credit.rows


def run(root, spec, seed, detector, teacher):
    base = root / str(seed)
    actor = initial_actor(spec, seed)
    for v in range(spec['rounds']):
        group = base / f'group-{v}'
        path = group / 'checkpoint.pt'
        if path.exists():
            saved = torch.load(path, weights_only=True)
            actor.load_state_dict(saved['actor'])
            actor.optimizer.load_state_dict(saved['optimizer'])
            continue
        headings = spec['train_headings'][v % len(spec['train_headings'])]
        train = [[x, y, h] for (x, y, _), h in zip(spec['train'], headings, strict=True)]
        for i in range(spec['group_size']):
            collect(
                detector,
                actor,
                dict(spec, train=train),
                group / f'g{v}-e{i}',
                seed * 100 + 80 + v,
                4000000 + seed * 100 + v * 10 + i,
                teacher,
            )
        stats, rows = update(actor, spec, group, v)
        write_json(group / 'update.json', stats)
        write_json(group / 'credit.json', rows)
        torch.save(
            {'actor': actor.state_dict(), 'optimizer': actor.optimizer.state_dict()}, path.with_suffix('.tmp')
        )
        path.with_suffix('.tmp').replace(path)
        print('Updated', seed, v, stats, flush=True)
    torch.save(actor.state_dict(), base / 'actor.pt')
    actor.eval()
    for i, layout in enumerate(spec['held_out']):
        collect(detector, actor, spec, base / 'eval' / layout, 940000 + i, 0, layout=layout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, default=config.ROOT / 'configs/grpo_stage7.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = read(args.spec)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    teacher = BranchTeacher(timeout=40.0)
    try:
        manifest = {
            'spec': spec,
            'parent': {
                str(s): hashlib.sha256(parent(spec, s).read_bytes()).hexdigest() for s in spec['seeds']
            },
            'teacher': teacher.model,
            'question': teacher.question,
            'mapper': os.getenv('QWEN_MODEL', 'qwen3.8-flash'),
            'localizer': 'apex_single_label_center',
            'box': 0.3,
            'text': 0.7,
            'appearance_check': False,
        }
        path = args.output / 'manifest.json'
        if path.exists() and read(path) != manifest:
            raise ValueError('Use a fresh output directory')
        write_json(path, manifest)
        detector = ApexInference()
        for seed in spec['seeds']:
            run(args.output, spec, seed, detector, teacher)
    finally:
        teacher.close()


if __name__ == '__main__':
    main()
