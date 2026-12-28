"""On-policy AirSim training with post-episode Bailian selection and action substitution."""

import argparse
import asyncio
import hashlib
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from uav_search import config
from uav_search.action_branch import BranchTeacher, Flight, choose, vector
from uav_search.apex_branch_map import ApexInference
from uav_search.fleet_airsim import configure_scene
from uav_search.fleet_search import load_profile
from uav_search.grpo_stage2 import read
from uav_search.grpo_stage5 import DirectionalGRPO
from uav_search.train_fleet import Episode, launch_episode, write_json


def scenario(spec, layout):
    task, options = load_profile(config.ROOT / spec['profile'], 2)
    record = next(
        t for t in read(config.ROOT / 'uav_search/task_map/val_tasks.json') if t['task_id'] == spec['task_id']
    )
    settings = spec['train'] if layout == 'train' else spec['held_out'][layout]
    aircraft = tuple(
        replace(a, spawn_ned=(x, y, 0), region_xy=tuple(region), initial_heading_deg=yaw)
        for a, (x, y, yaw), region in zip(task.aircraft, settings, spec['region_xy'], strict=True)
    )
    task = replace(
        task,
        aircraft=aircraft,
        description=record['description'],
        target_id=record['object_name'],
        detector_labels=(record['object_name'],),
        task_id=str(spec['task_id']),
        timeout_s=spec['seconds'],
        max_steps_per_uav=spec['steps'],
        map_origin_ned=(-165, 55, -35),
    )
    task.validate_launch()
    return task, replace(options, camera_pitch_deg=spec['camera_pitch_deg']), record


def parent(spec, seed):
    return config.ROOT / spec['continuation'] / str(seed) / 'chain' / 'actor.pt'


def initial_actor(spec, seed, layout='train'):
    actor = DirectionalGRPO(scenario(spec, layout)[0], seed, spec['direction_lr'])
    actor.load_state_dict(torch.load(parent(spec, seed), weights_only=True))
    return actor


def compact(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, dict):
        return {k: compact(x) for k, x in v.items() if k != 'input_hash'}
    if isinstance(v, list):
        return [compact(x) for x in v]
    return v


def score(teacher, flight, ep):
    observable = replace(ep, timeline=compact([{'initial_map': flight.initial}, *ep.timeline]))
    expected = sum(f['teacher_eligible'] for step in ep.steps for f in step.feedback.values())
    for _ in range(3):
        answers = teacher.scores(observable, flight.task.description)
        scores = {key: s for key, s, status, model in answers if status == 'ok'}
        if len(scores) == expected:
            return scores
        print(
            'Incomplete teacher',
            [(key, status) for key, _, status, _ in answers if status != 'ok'],
            flush=True,
        )
        time.sleep(2)
    raise RuntimeError('Incomplete teacher group')


def outcome(m):
    if m['safety_violation']:
        return 'collision'
    if m['correct_localization']:
        return 'success'
    return 'wrong' if m['confirmation'] else 'timeout'


def valid_pair(main, replay, changed):
    a, b = main.result, replay.result
    if outcome(a) != outcome(b) or a['ticks'] != b['ticks']:
        return False
    if a['confirmation'] and (
        a['confirmation']['uav'] != b['confirmation']['uav']
        or math.dist(a['confirmation']['point_ned'], b['confirmation']['point_ned']) > 2.0
    ):
        return False
    for e in replay.timeline:
        if [x['action'] for x in main.timeline[e['tick']]['actions']] != [x['action'] for x in e['actions']]:
            return False
    return not (a['safety_violation'] or changed.result['safety_violation'])


def gain(m, budget):
    return float(m['correct_localization']) - 0.2 * m['ticks'] / budget


async def branch(flight, main, scores, spec, folder):
    action = choose(main.timeline, scores, spec['min_score'])
    if not action or main.result['safety_violation']:
        return None, {}
    fork = flight.forks[action['tick']]
    n, key = action['uav'], action['id']
    original = action['action']
    i = flight.names.index(n)
    logits = flight.controller(fork.state).detach()[i]
    alternative = max((a for a in action['legal'] if a != original), key=lambda a: float(logits[a]))
    write_json(
        folder / 'fork.json',
        {
            'tick': fork.tick,
            'kinematics': {name: vector(k).tolist() for name, k in fork.kinematics.items()},
            'time': fork.elapsed,
            'numbers': fork.numbers,
            'selected': key,
            'original': original,
            'alternative': alternative,
            'input_hash': main.timeline[fork.tick]['input_hash'],
        },
    )
    # Store the observations, semantic layers, masks, motion states and exact sampling inputs.
    torch.save(fork, folder / 'fork.pt')
    results = {}
    for label in ('replay', 'changed') if flight.sample_seed % 2 else ('changed', 'replay'):
        ep = await flight.fly(None, fork, None if label == 'replay' else (n, alternative))
        results[label] = ep
        write_json(folder / f'{label}.json', {'metrics': ep.result, 'timeline': ep.timeline})
        print(folder, label, ep.result['ticks'], outcome(ep.result), flush=True)
        if ep.result['safety_violation']:
            return {'key': key, 'valid': False, 'reason': 'collision', 'effect': 0.0}, {}
    replay, changed = results['replay'], results['changed']
    valid = valid_pair(main, replay, changed)
    a, b = replay.result, changed.result
    effect = gain(a, spec['steps']) - gain(b, spec['steps']) if valid else 0.0
    links = main.timeline[fork.tick]['peer_effects'].get(key, [])
    # Keep only sources whose removal reduced the probability of the chosen response.
    supporting = [e for e in links if e['delta'] > 1e-6 and e['source'] in scores]
    source = max(supporting, key=lambda e: e['delta'])['source'] if supporting else None
    alt = {key: flight.alts[key, source]} if source else {}
    return {
        'key': key,
        'score': scores[key],
        'tick': fork.tick,
        'uav': n,
        'original': original,
        'alternative': alternative,
        'source': source,
        'valid': valid,
        'effect': effect,
        'replay': outcome(a),
        'changed': outcome(b),
        'replacement_blocked': changed.timeline[0]['actions'][i]['blocked'],
        'replay_ticks': a['ticks'],
        'changed_ticks': b['ticks'],
    }, alt


async def execute(flight, teacher, folder, spec, env_seed, sample_seed):
    flight.sample_seed = sample_seed
    flight.greedy = teacher is None
    flight.ep_id = folder.name
    try:
        initial = await flight.start(env_seed)
        main = await flight.fly(initial)
        print(folder, 'main', main.result['ticks'], outcome(main.result), flush=True)
        write_json(folder / 'trajectory.json', {'initial': flight.initial, 'timeline': main.timeline})
        torch.save(main.steps, folder / 'steps.pt')
        scores, trial, alt = {}, None, {}
        if teacher:
            scores = score(teacher, flight, main)
            write_json(folder / 'scores.json', scores)
            trial, alt = await branch(flight, main, scores, spec, folder)
            torch.save(alt, folder / 'alternate_input.pt')
        main.result.update(env_seed=env_seed, sample_seed=sample_seed, trial=trial)
        return main
    finally:
        await flight.close()


def load_episode(folder):
    return Episode(
        torch.load(folder / 'steps.pt', weights_only=False),
        read(folder / 'trajectory.json')['timeline'],
        0.0,
        read(folder / 'metrics.json'),
    )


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
    for attempt in range(3):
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
                flight = Flight(task, options, detector, actor, record['object_position'])
                ep = asyncio.run(execute(flight, teacher, folder, spec, env_seed, sample_seed))
            ep.result['retries'] = attempt
            write_json(folder / 'metrics.tmp', ep.result)
            (folder / 'metrics.tmp').replace(done)
            return ep
        except Exception as exc:
            print('Interrupted', folder, type(exc).__name__, str(exc)[:160], flush=True)
            if attempt == 2 or isinstance(exc, (ValueError, TypeError, AttributeError, KeyError)):
                raise


def verified_effect(trial):
    """A faster miss is never a positive training target."""
    if not trial or not trial['valid'] or trial.get('replacement_blocked'):
        return 0.0
    if 'replay' in trial and 'success' not in (trial['replay'], trial['changed']):
        return 0.0
    return trial['effect']


class BranchCredit:
    """Apply signed outcome credit only to the sampled action, never train branches as rollouts."""

    def __init__(self, batch, scores, spec, alternates):
        self.terms = {}
        self.links = []
        self.rows = []
        self.weight = spec['dependency_weight']
        center = sum(scores.values()) / len(scores)
        for ep, alt in zip(batch, alternates, strict=True):
            trial = ep.result['trial']
            terminal = ep.timeline[-1].get('localization', {}).get('source')
            for step in ep.steps:
                for i, d in enumerate(step.decisions.values()):
                    key = d.action_id
                    if key not in scores:
                        continue
                    s = scores[key]
                    base = spec['teacher_weight'] * (s - center)
                    if key == terminal and not ep.result['correct_localization']:
                        base = -spec['teacher_weight'] * s
                    branch_term = 0.0
                    role = 'ordinary'
                    if trial and key == trial['key']:
                        role = 'tested'
                        # Abstain on non-reproducible forks and remove the teacher bonus for ties.
                        base = 0.0
                        if trial['valid'] and not trial['replacement_blocked']:
                            signal = verified_effect(trial) * s
                            branch_term = spec['branch_weight'] * signal
                            if signal:
                                self.links.append((step, i, d, trial['alternative'], signal, alt.get(key)))
                    if (
                        trial
                        and trial.get('source') == key
                        and trial['valid']
                        and not trial['replacement_blocked']
                    ):
                        role = 'peer_source'
                        # Only attribute upstream when the exact source influenced the response distribution.
                        branch_term = (
                            0.5 * spec['branch_weight'] * verified_effect(trial) * trial['score'] * s
                        )
                    self.terms[key] = base + branch_term
                    self.rows.append(
                        {
                            'action': key,
                            'role': role,
                            'score': s,
                            'teacher': base,
                            'branch': branch_term,
                            'term': base + branch_term,
                        }
                    )

    def loss(self, actor, predictions):
        terms = []
        for step, i, d, replacement, signal, removed in self.links:
            logits = predictions[id(step)][i]
            preference = logits[d.action] - logits[replacement]
            sign = math.copysign(1.0, signal)
            term = F.softplus(-sign * preference)
            if removed is not None:
                # Keep the earlier map-dependence objective, now gated by actual reroll outcomes.
                mask = torch.as_tensor(d.mask)
                p = logits.masked_fill(~mask, -torch.inf).log_softmax(-1)[d.action]
                q = actor(removed)[i].masked_fill(~mask, -torch.inf).log_softmax(-1)[d.action]
                term = term + F.softplus(-sign * (p - q))
            terms.append(abs(signal) * term)
        return self.weight * torch.stack(terms).mean()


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
    credit = BranchCredit(batch, scores, spec, alternates)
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
        for i in range(spec['group_size']):
            collect(
                detector,
                actor,
                spec,
                group / f'g{v}-e{i}',
                seed * 100 + 80 + v,
                3000000 + seed * 100 + v * 10 + i,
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
    parser.add_argument('--spec', type=Path, default=config.ROOT / 'configs/grpo_stage6.json')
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
