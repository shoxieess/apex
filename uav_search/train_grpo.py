"""Run paired GRPO ablations with a shared initial on-policy group."""
import asyncio
import hashlib
import json
import os
import socket
import time

import torch

from uav_search.fleet_grpo import FleetGRPO
from uav_search.fleet_mappo import hand_scores
from uav_search.fleet_search import Inference
from uav_search.train_fleet import AirSimSearch, launch_episode, summarize, write_json


def score_group(teacher, batch, goal, run, version):
    """Cache only complete groups with identical observable inputs and teacher settings."""
    path = run / f'scores-{version}.json'
    key_path = run / f'teacher-{version}.json'
    prompt = dict(model=teacher.model, endpoint=teacher.endpoint, question=teacher.question,
                  schema='systemone-noul-v1', goal=goal, coordinate_system='scene_ned_m')
    payload = json.dumps([prompt, [e.timeline for e in batch]], sort_keys=True).encode()
    signature = hashlib.sha256(payload).hexdigest()
    if path.exists() and key_path.exists() and json.loads(key_path.read_text())['input_hash'] == signature:
        cached = json.loads(path.read_text())
        if all(answer['status'] == 'ok' for answer in cached):
            return {answer['action_id']: answer['score'] for answer in cached}
    started = time.monotonic()
    answers = [answer for episode in batch for answer in teacher.scores(episode, goal)]
    write_json(path, [dict(action_id=k, score=v, status=s, model=m) for k, v, s, m in answers])
    write_json(key_path, dict(prompt, input_hash=signature, seconds=time.monotonic()-started))
    return {k: v for k, v, s, m in answers if s == 'ok'}


def compare(task, options, args, settings, teachers, reference):
    detector = Inference(args.detector_device, args.detector_device)
    detector.target_models = detector.dino(args.detector_device)
    port = args.port

    def collect(actor, directory, episode_id, seed, version, greedy=False):
        nonlocal port
        folder = directory / episode_id
        folder.mkdir(parents=True)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', port))
        os.environ['AIRSIM_PORT'] = str(port)
        path = folder / 'simulator_settings.json'
        write_json(path, dict(settings, ApiServerPort=port))
        port += 1
        search = AirSimSearch(task, options, detector, actor, reference)
        started = time.monotonic()
        with (folder / 'simulator.log').open('w') as log, launch_episode(path, log):
            episode = asyncio.run(search.episode(episode_id, seed, greedy))
        if not greedy and not episode.steps:
            raise RuntimeError(f'{episode_id} had no decisions, check flight budget and partitions')
        write_json(folder / 'trajectory.json', episode.timeline)
        write_json(folder / 'metrics.json', dict(episode.result, seed=seed, policy_version=version,
                   episode_id=episode_id, group_id=directory.name, sampling_seconds=time.monotonic()-started))
        torch.save(episode.steps, folder / 'steps.pt')
        print(episode_id, episode.result, flush=True)
        return episode

    actors = {mode: FleetGRPO(task, args.seed) for mode in args.modes}
    if args.eval_actor:
        actors['checkpoint'].load_state_dict(torch.load(args.eval_actor, map_location='cpu', weights_only=True))
        (args.output / 'checkpoint').mkdir()
    history = {mode: [] for mode in actors}
    for version in range(args.train_episodes // args.episodes_per_update):
        for mode, actor in actors.items():
            run = args.output / mode
            run.mkdir(exist_ok=True)
            directory = args.output / 'initial' if version == 0 else run / f'group-{version}'
            if version or mode == args.modes[0]:
                torch.manual_seed(args.seed + 1000 + version)
                batch = [collect(actor, directory, f'g{version}-e{i}', args.seed + version, version)
                         for i in range(args.episodes_per_update)]
            scores = {}
            if mode == 'hand':
                for episode in batch:
                    scores.update(hand_scores(episode))
            elif mode in teachers:
                scores = score_group(teachers[mode], batch, task.description, run, version)
            stats = actor.update(batch, scores, args.teacher_weight, task.timeout_s)
            history[mode].append(stats)
            write_json(run / 'updates.json', history[mode])
            torch.save(actor.state_dict(), run / 'actor.pt')
            print(mode, stats, flush=True)
    for mode, teacher in teachers.items():
        if not any(row['teacher_applied'] for row in history[mode]):
            raise RuntimeError(f'{teacher.provider} supplied too few usable scores across all groups')
    report = {}
    for mode, actor in actors.items():
        actor.eval()
        results = [collect(actor, args.output / mode, f'eval-{i}', args.seed + 100000 + i,
                           len(history[mode]), True).result for i in range(args.eval_episodes)]
        report[mode] = dict(summarize(results), updates=history[mode],
                            safety_events=sum(bool(row.get('safety_violation')) for row in results),
                            false_localizations=sum(row['confirmation'] is not None and not row['correct_localization']
                                                    for row in results),
                            zero_variance_fraction=sum(row['reward_variance'] == 0 for row in history[mode])
                                                   / len(history[mode]) if history[mode] else None)
        write_json(args.output / 'comparison.json', report)
    return report
