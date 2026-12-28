"""Paired AirSim study. Resume only from your own local rollout directory."""
import argparse
import asyncio
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import socket
import time

import torch

from uav_search import config
from uav_search.fleet_airsim import configure_scene
from uav_search.fleet_grpo import FleetGRPO
from uav_search.fleet_mappo import BailianDecisionTeacher, hand_scores
from uav_search.fleet_search import Inference, load_profile
from uav_search.train_fleet import AirSimSearch, Episode, launch_episode, write_json
from uav_search.train_grpo import score_group

MODES = ('baseline', 'hand', 'bailian')


def read(path):
    return json.loads(path.read_text())


def layouts(task, spec, new_tasks=None):
    result = {}
    for name, entries in spec.items():
        aircraft = tuple(replace(a, spawn_ned=tuple(b['spawn_ned']), region_xy=tuple(b['region_xy']),
                                 initial_heading_deg=b['initial_heading_deg'])
                         for a, b in zip(task.aircraft, entries, strict=True))
        changes = {}
        if name in (new_tasks or {}):
            target = new_tasks[name]
            changes = dict(target_id=name, task_id=name, description=target['description'],
                           detector_labels=tuple(target['labels']), map_origin_ned=tuple(target['origin']))
            if "cruise_z" in target:
                changes["cruise_z"] = target["cruise_z"]
        layout = replace(task, aircraft=aircraft, **changes)
        layout.validate_launch()
        if aircraft == task.aircraft or layout in result.values():
            raise ValueError('Duplicate evaluation layout')
        result[name] = layout
    return result


class Study:
    def __init__(self, root, spec):
        if spec.get('verified'):
            raise ValueError('This archived study used a removed visual verifier. Use the offline audit to read its results.')
        self.root, self.spec = root, spec
        task, self.options = load_profile(config.ROOT / spec['profile'], 2)
        self.task = replace(task, max_steps_per_uav=spec['steps'], timeout_s=spec['seconds'])
        self.modes = ('chain',) if spec.get('chain') else MODES
        self.new_tasks = {}
        if spec.get('new_tasks'):
            official = {r['task_id']:r for r in read(config.ROOT/'uav_search/task_map/val_tasks.json')}
            for name, params in spec['new_tasks'].items():
                record = official[params['id']]
                self.new_tasks[name] = dict(params, description=record['description'], scene=record['map'],
                                            position_ned=record['object_position'])
        self.held_out = layouts(self.task, spec['held_out'], self.new_tasks)
        self.reference = read(config.ROOT / spec['reference'])
        if (self.reference['target_id'], self.reference['coordinate_system']) != (task.target_id, task.coordinate_system):
            raise ValueError('Wrong reference')
        self.settings = read(config.ROOT / 'settings.json')
        manifest = dict(spec=spec, train=asdict(self.task), options=asdict(self.options), reference=self.reference,
                        settings=self.settings, modes=MODES, appearance='detector', model='decision-model')
        if spec.get('chain'):
            manifest.update(modes=self.modes, new_tasks=self.new_tasks, intervention='hide_peer_interest')
        if spec.get('continuation'):
            manifest.pop('intervention')
            manifest['policy'] = 'directional'
        root.mkdir(exist_ok=True, parents=True)
        path = root / 'manifest.json'
        if path.exists():
            saved = read(path)
            saved['options'].pop('min_visual_confidence', None)
            if saved != json.loads(json.dumps(manifest)):
                raise ValueError('Use a new directory for a different study')
        else:
            write_json(path, manifest)
        self.detector = Inference('cuda', 'cuda')
        self.port = 42010

    def collect(self, actor, task, folder, env_seed, sample_seed, version, greedy=False, *, hide_peer=False):
        done = folder / 'metrics.json'
        if done.exists():
            metrics = read(done)
            if metrics.get('hide_peer_interest', False) != hide_peer:
                raise ValueError('Incompatible intervention')
            if (metrics['env_seed'], metrics['sample_seed'], metrics['version']) != (env_seed, sample_seed, version):
                raise ValueError('Incompatible episode')
            return Episode(torch.load(folder/'steps.pt', weights_only=False), read(folder/'trajectory.json'), 0., metrics)
        if self.detector.target_models is None:
            self.detector.target_models = self.detector.dino('cuda')
        folder.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            while True:
                self.port += 1
                try:
                    with socket.socket() as probe:
                        probe.bind(('127.0.0.1', self.port))
                    break
                except OSError:
                    if self.port >= 64000:
                        raise
            os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(self.port))
            settings = configure_scene(self.settings, task, self.port)
            path = folder / 'simulator_settings.json'
            write_json(path, dict(settings, LocalHostIp='127.0.0.1'))
            scene, reference = 'CabinLake', self.reference
            if task.target_id in self.new_tasks:
                entry = self.new_tasks[task.target_id]
                scene = entry['scene']
                reference = dict(self.reference, target_id=task.target_id, position_ned=entry['position_ned'])
            search = AirSimSearch(task, self.options, self.detector, actor, reference)
            search.hide_peer_interest = hide_peer
            torch.manual_seed(sample_seed)
            started = time.monotonic()
            try:
                with (folder/'simulator.log').open('a') as log, launch_episode(path, log, scene):
                    ep = asyncio.run(search.episode(folder.name, env_seed, greedy))
                if not ep.steps:
                    raise RuntimeError('No policy decisions')
                break
            except Exception as error:
                print('Infrastructure failure', folder, attempt, type(error).__name__, str(error)[:160], flush=True)
                if attempt == 2:
                    raise
        ep.result.update(env_seed=env_seed, sample_seed=sample_seed, version=version,
                         sampling_seconds=time.monotonic()-started, retries=attempt)
        if self.spec.get('chain'):
            ep.result['hide_peer_interest'] = hide_peer
        write_json(folder/'trajectory.json', ep.timeline)
        torch.save(ep.steps, folder/'steps.pt')
        write_json(folder/'metrics.tmp', ep.result)
        (folder/'metrics.tmp').replace(done)
        print(folder, ep.result['ticks'], ep.result['correct_localization'], ep.result['safety_violation'], flush=True)
        return ep

    def run_seed(self, seed, teacher):
        spec = self.spec
        root = self.root / str(seed)
        actors = {mode: FleetGRPO(self.task, seed) for mode in self.modes}
        for version in range(spec['rounds']):
            for mode, actor in actors.items():
                run = root / mode
                run.mkdir(exist_ok=True, parents=True)
                checkpoint = run / f'round-{version}.pt'
                if checkpoint.exists():
                    state = torch.load(checkpoint, weights_only=True)
                    actor.load_state_dict(state['actor'])
                    actor.optimizer.load_state_dict(state['optimizer'])
                    continue
                group = root/'initial' if version == 0 else run/f'group-{version}'
                batch = [self.collect(actor, self.task, group/f'g{version}-e{i}', seed*100+version,
                                      1000000 + seed*100+version*10+i, version) for i in range(spec['group_size'])]
                scores = {}
                if mode == 'chain':
                    from uav_search.chain_credit import trace, teacher_view
                    views = []
                    for i, ep in enumerate(batch):
                        graph = trace(actor, self.task, self.options.candidate_max_age_s, ep)
                        write_json(group/f'g{version}-e{i}'/'chain.json', graph)
                        views.append(replace(ep, timeline=teacher_view(graph)))
                    for attempt in range(3):
                        scores = score_group(teacher, views, self.task.description, run, version)
                        expected = {d.action_id for ep in batch for step in ep.steps
                                    for name,d in step.decisions.items()
                                    if d is not None and step.feedback[name]['teacher_eligible']}
                        if scores.keys() == expected and len(scores) >= 4:
                            break
                        if attempt == 2:
                            raise RuntimeError(f'Incomplete decision-model scores in {run}, round {version}')
                        time.sleep(5)
                if mode == 'hand':
                    scores = {k: v for e in batch for k, v in hand_scores(e).items()}
                if mode == 'bailian':
                    scores = score_group(teacher, batch, self.task.description, run, version)
                stats = actor.update(batch, scores, spec['teacher_weight'], spec['seconds'])
                write_json(run/f'update-{version}.json', stats)
                torch.save(dict(actor=actor.state_dict(), optimizer=actor.optimizer.state_dict()), checkpoint.with_suffix('.tmp'))
                checkpoint.with_suffix('.tmp').replace(checkpoint)
                print(seed, mode, version, stats, flush=True)
        for mode, actor in actors.items():
            torch.save(actor.state_dict(), root/mode/'actor.pt')
        for index, (name, task) in enumerate(self.held_out.items()):
            start = (index + seed) % len(self.modes)
            for mode in self.modes[start:] + self.modes[:start]:
                actor = FleetGRPO(task, seed)
                actor.load_state_dict(actors[mode].state_dict())
                actor.eval()
                tests = ['eval']
                if mode == 'chain':
                    tests.append('intervention')
                    if (index+seed)%2:
                        tests.reverse()
                for test in tests:
                    folder = root/mode/test/name
                    ep = self.collect(actor, task, folder, 900000+index, 0, spec['rounds'], True,
                                      hide_peer=test=='intervention')
                    if mode == 'chain' and test == 'eval':
                        from uav_search.chain_credit import trace
                        write_json(folder/'chain.json', trace(actor, task, self.options.candidate_max_age_s, ep))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec', type=Path, default=config.ROOT/'configs/grpo_stage2.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = read(args.spec)
    if spec.get('continuation'):
        parser.error('Use uav_search.grpo_stage5 for continuation training')
    study = Study(args.output, spec)
    if study.spec.get('chain'):
        from uav_search.chain_credit import ChainTeacher
        teacher = ChainTeacher(timeout=30.)
    else:
        teacher = BailianDecisionTeacher(timeout=30.)
    try:
        for seed in study.spec['seeds']:
            study.run_seed(seed, teacher)
    finally:
        teacher.close()


if __name__ == '__main__':
    main()
