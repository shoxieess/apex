"""Collect and compare double-UAV GRPO or MAPPO rollouts in the AirSim CabinLake scene."""

import argparse
import asyncio
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import time

import numpy as np
import torch

from uav_search import config
from uav_search.action_model_inputs_test import _crop_rotate_and_pad
from uav_search.cli import stop_simulator, wait_for_simulator
from uav_search.fleet_airsim import FleetAirSim, ObservationSyncError, VehicleContact, configure_scene, heading_error
from uav_search.fleet_mappo import BailianDecisionTeacher, FleetMAPPO, JevTeacher, Transition, hand_scores
from uav_search.fleet_memory import SHAPE, FleetMemory
from uav_search.fleet_search import Inference, endpoint_at, independent_match, load_profile
from uav_search.policy_runtime import policy_inputs

TURNS = (0., -90., 90., 180.)


@dataclass
class Episode:
    steps: list
    timeline: list
    bootstrap: float
    result: dict


class SharedClues:
    def __init__(self, memory, max_age):
        self.memory = memory
        self.max_age = max_age
        self.at_cell = {}

    def proposals(self, frame, detections, action_id, tick):
        clues = []
        for index, detection in enumerate(detections):
            point, confidence = np.asarray(detection['point']), float(detection['confidence'])
            if not np.isfinite(point).all() or not 0 < confidence <= 1:
                continue
            cell = self.memory.grid(point)
            if not self.memory.bounded(cell):
                continue
            clues.append(dict(evidence_id=f'{frame.key}:{index}', uav_id=frame.uav_id, tick=tick,
                              observation_id=frame.key, source_action_id=action_id,
                              capture_ns=frame.sim_time_ns, cell=cell.tolist(), point_ned=point.tolist(),
                              camera_ned=frame.target.position.to_numpy_array().tolist(),
                              confidence=confidence, label=detection['detector_phrase'], box=detection['box']))
        return clues

    def publish(self, clues, tick):
        new, committed = [], []
        for clue in clues:
            cell = (clue['uav_id'], *clue['cell'])
            previous = self.at_cell.get(cell)
            if previous is None or clue['capture_ns'] - previous['capture_ns'] > self.max_age * 1e9:
                new.append(clue['evidence_id'])
            elif previous['confidence'] >= clue['confidence']:
                continue
            self.memory.version += 1
            clue = dict(clue, committed_tick=tick, map_version=self.memory.version)
            self.at_cell[cell] = clue
            committed.append(clue)
        return new, committed

    def fuse(self, snapshot, decision_ns, *, exclude=None, only_source=None):
        attraction = snapshot.attraction.copy()
        ids = np.zeros(SHAPE, dtype=np.int32)
        codebook = [None]
        for clue in self.at_cell.values():
            if clue['evidence_id'] == exclude or (only_source is not None and clue['uav_id'] != only_source):
                continue
            if not 0 <= decision_ns - clue['capture_ns'] <= self.max_age * 1e9:
                continue
            cell = tuple(clue['cell'])
            if clue['confidence'] <= attraction[cell + (0,)]:
                continue
            attraction[cell + (0,)] = clue['confidence']
            ids[cell] = len(codebook)
            codebook.append(clue)
        return replace(snapshot, attraction=attraction), ids, codebook

    @staticmethod
    def winners(attraction, ids, codebook):
        # Map the policy's pooled interest peaks back to their source observations.
        scores = torch.as_tensor(np.ascontiguousarray(attraction), dtype=torch.float32)[None]
        _, indices = torch.nn.functional.adaptive_max_pool3d(scores, (2, 5, 5), return_indices=True)
        codes = ids.transpose(2, 0, 1).ravel()[indices.numpy()]
        return [codebook[int(code)] for code in np.unique(codes) if code]

    def global_winners(self, fused):
        snapshot, ids, codebook = fused
        return self.winners(snapshot.attraction[..., 0].transpose(2, 0, 1), ids, codebook)

    def read(self, fused, frame, *, pooled=False):
        snapshot, ids, codebook = fused
        centre = self.memory.grid(frame.position)
        orientation = int(math.floor((45 - frame.yaw_deg) / 90)) % 4
        cropped = _crop_rotate_and_pad(ids, centre, (20, 20, 10), 0, orientation)
        inputs = policy_inputs(self.memory, snapshot, frame)
        visible = (self.winners(inputs['attraction_map_input'], cropped, codebook) if pooled else
                   [codebook[int(code)] for code in np.unique(cropped) if code])
        return {key: np.ascontiguousarray(channel) for key, channel in inputs.items()}, visible


class AirSimSearch:
    def __init__(self, task, options, detector, controller, reference):
        self.task, self.options, self.detector, self.controller = task, options, detector, controller
        self.reference = reference
        self.hide_peer_interest = False
        self.joint_policy = hasattr(controller, 'joint')

    @staticmethod
    def confirm(pairs, tick):
        if not pairs:
            return None
        previous, current = pairs[0]
        point = (np.asarray(previous['point_ned']) + current['point_ned']) / 2
        return dict(point_ned=point.tolist(), evidence_ids=[previous['evidence_id'], current['evidence_id']],
                    uav_ids=[previous['uav_id'], current['uav_id']], sim_tick=tick)

    async def capture(self, platform, name, frame_numbers):
        frame_numbers[name] += 1
        for attempt in range(3):
            try:
                return await platform.capture(name, frame_numbers[name])
            except ObservationSyncError:
                if attempt == 2:
                    raise
                await asyncio.sleep(.25)

    async def act(self, platform, name, frame, decision, frame_numbers):
        if decision is None:
            return frame, dict(actor_eligible=False, teacher_eligible=False, blocked='no_reachable_action', moved_m=0.)
        vehicle = platform.vehicles[name]
        heading = frame.yaw_deg + TURNS[decision.action]
        await platform.call(name, vehicle.face, heading)
        turned = await self.capture(platform, name, frame_numbers)
        if abs(heading_error(turned.yaw_deg, heading)) > 8:
            return turned, dict(actor_eligible=True, teacher_eligible=False, blocked='heading_unavailable', moved_m=0.)
        endpoint = endpoint_at(turned.position, turned.yaw_deg, self.options.step_m, self.task.cruise_z)
        end, reason = await platform.call(name, vehicle.move, turned, endpoint)
        after = await self.capture(platform, name, frame_numbers) if reason is None else turned
        if not vehicle.aircraft.contains(end):
            raise VehicleContact(f'{name} left its AirSim search partition')
        return after, dict(actor_eligible=True, teacher_eligible=True, blocked=reason,
                           moved_m=float(np.linalg.norm(end[:2] - turned.position[:2])))

    async def episode(self, episode_id, seed, greedy):
        platform = FleetAirSim(self.task, self.options.camera_pitch_deg)
        names = tuple(platform.vehicles)
        frame_numbers = dict.fromkeys(names, 0)
        memory = FleetMemory(self.task)
        clues = SharedClues(memory, self.options.candidate_max_age_s)
        timeline, steps = [], []
        prior_views = {name: set() for name in names}
        rng = np.random.default_rng(seed)
        try:
            await asyncio.gather(*(platform.call(name, v.start) for name, v in platform.vehicles.items()))
            await asyncio.gather(*(platform.call(name, v.face, float(v.aircraft.initial_heading_deg + offset))
                                   for (name, v), offset in zip(platform.vehicles.items(), rng.integers(-10, 11, len(names)))))
            frames = dict(zip(names, await asyncio.gather(*(self.capture(platform, name, frame_numbers) for name in names))))
            for frame in frames.values():
                memory.update_geometry(self.task.key, frame)
            started = time.monotonic()
            first_pair = None
            sensor_abort = None
            violation = None
            match, repeat_count, attempted = None, 0, 0
            success_time, capped_time = None, self.task.timeout_s
            for tick in range(self.task.max_steps_per_uav):
                if time.monotonic() - started >= self.task.timeout_s:
                    break
                decision_ns = max(frame.sim_time_ns for frame in frames.values())
                snapshot = memory.snapshot(None, time.monotonic())
                fused = clues.fuse(snapshot, decision_ns)
                readings = {name: clues.read(fused, frames[name], pooled=self.joint_policy) for name in names}
                observations = {name: read[0] for name, read in readings.items()}
                masks = {}
                for name, vehicle in platform.vehicles.items():
                    frame = frames[name]
                    masks[name] = np.asarray([vehicle.aircraft.contains(endpoint_at(
                        frame.position, frame.yaw_deg + turn, self.options.step_m, self.task.cruise_z), margin=1.5)
                        for turn in TURNS])
                if self.hide_peer_interest:
                    if not greedy or not self.joint_policy:
                        raise ValueError('Peer intervention is only for frozen greedy evaluation')
                    # Each head sees only its own detections, even in the peer encoder. Keep
                    # geometry, detector, physical motion and the grounding buffer unchanged.
                    decisions, states, readings = {}, [], {}
                    for receiver in names:
                        own = clues.fuse(snapshot, decision_ns, only_source=receiver)
                        views = {n: clues.read(own, frames[n], pooled=True) for n in names}
                        state, candidates = self.controller.joint(
                            own[0], {n: v[0] for n,v in views.items()}, frames, memory.origin,
                            masks, episode_id, tick, True)
                        states.append(state)
                        decisions[receiver] = candidates[receiver]
                        readings[receiver] = (views[receiver][0], views[receiver][1] + clues.global_winners(own))
                    central, global_clues, value = torch.stack(states), [], 0.
                elif self.joint_policy:
                    global_clues = clues.global_winners(fused)
                    if hasattr(self.controller, 'peer_direction'):
                        for n, frame in frames.items():
                            observations[n]['peer_direction'] = self.controller.peer_direction(n, frame, global_clues)
                    central, decisions = self.controller.joint(fused[0], observations, frames, memory.origin,
                                                                masks, episode_id, tick, greedy)
                    value = 0.
                else:
                    central = self.controller.central_state(observations, frames, memory.origin)
                    decisions = {name: self.controller.decide(name, f'{episode_id}:{name}:{tick}',
                                 observations[name], masks[name], greedy=greedy) for name in names}
                    value = self.controller.value(central)
                input_clues = {}
                for name, frame in frames.items():
                    mask, decision = masks[name], decisions[name]
                    action_id = f'{episode_id}:{name}:{tick}'
                    visible = readings[name][1]
                    if self.joint_policy:
                        # The shared branch max-pools attraction. Include its winning global evidence.
                        visible = list({c['evidence_id']: c for c in [*visible, *global_clues]}.values())
                    input_clues[name] = visible
                    timeline.append(dict(event='decision', sim_tick=tick, sim_time_ns=decision_ns,
                                         observation_capture_ns=frame.sim_time_ns,
                                         uav_id=name, action_id=action_id, observation_id=frame.key,
                                         map_version=fused[0].version, position_ned=frame.position.tolist(),
                                         crop_center=memory.grid(frame.position).tolist(), yaw_deg=frame.yaw_deg,
                                         action=None if decision is None else decision.action,
                                         turn_deg=None if decision is None else TURNS[decision.action],
                                         action_mask=mask.tolist(), visible_evidence_ids=[c['evidence_id'] for c in visible],
                                         visible_peer_evidence_ids=[c['evidence_id'] for c in visible if c['uav_id'] != name]))
                if not any(decisions.values()):
                    break
                results = await asyncio.gather(*(self.act(platform, name, frames[name], decisions[name],
                                                          frame_numbers) for name in names), return_exceptions=True)
                if greedy and any(isinstance(r, ObservationSyncError) for r in results):
                    sensor_abort = next(str(r) for r in results if isinstance(r, ObservationSyncError))
                    violation = next((str(r) for r in results if isinstance(r, VehicleContact)), None)
                    for name, outcome in zip(names, results):
                        decision = decisions[name]
                        timeline.append(dict(event='action_feedback', sim_tick=tick, uav_id=name,
                                             action_id=decision.action_id if decision else None,
                                             sensor_abort=sensor_abort, teacher_eligible=False,
                                             blocked=str(outcome) if isinstance(outcome, Exception)
                                             else outcome[1]['blocked']))
                    attempted += sum(d is not None for d in decisions.values())
                    steps.append(Transition(decisions, central, value, -1. if violation else 0., {}))
                    break
                for outcome in results:
                    if isinstance(outcome, BaseException) and not isinstance(outcome, VehicleContact):
                        raise outcome
                violation = next((str(r) for r in results if isinstance(r, VehicleContact)), None)
                if not violation:
                    acted = dict(zip(names, results))
                    frames = {name: item[0] for name, item in acted.items()}
                    if any(np.linalg.norm(a.position - b.position) < self.task.min_separation_m
                           for a, b in combinations(frames.values(), 2)):
                        violation = 'minimum separation breached'
                if violation:
                    feedback = {}
                    for name, outcome in zip(names, results):
                        decision = decisions[name]
                        feedback[name] = dict(actor_eligible=decision is not None, teacher_eligible=False,
                                              blocked=str(outcome) if isinstance(outcome, VehicleContact)
                                              else outcome[1]['blocked'])
                        timeline.append(dict(event='action_feedback', sim_tick=tick, uav_id=name,
                                             action_id=decision.action_id if decision else None,
                                             safety_event=violation, **feedback[name]))
                    steps.append(Transition(decisions, central, value, -1., feedback))
                    attempted += sum(d is not None for d in decisions.values())
                    break
                feedback, next_clues, pairs, covered = {}, {}, [], 0
                for name, (frame, movement) in acted.items():
                    decision = decisions[name]
                    action_id = None if decision is None else decision.action_id
                    grid_view = (*memory.grid(frame.position), round(frame.yaw_deg / 45) % 8)
                    repeated = movement['teacher_eligible'] and grid_view in prior_views[name]
                    if movement['teacher_eligible']:
                        prior_views[name].add(grid_view)
                    repeat_count += repeated
                    attempted += decision is not None
                    before = np.logical_or.reduce([bank.explored for bank in memory.local.values()])
                    memory.update_geometry(self.task.key, frame)
                    new_voxels = int((memory.local[name].explored & ~before).sum())
                    covered += new_voxels
                    detections = self.detector.detect(frame, self.task, self.options) if movement['teacher_eligible'] else []
                    found = clues.proposals(frame, detections, action_id, tick)
                    next_clues[name] = found
                    visible_peer = {c['evidence_id'] for c in input_clues[name] if c['uav_id'] != name}
                    used = []
                    for current in found:
                        point = np.asarray(current['point_ned'])
                        for previous in clues.at_cell.values():
                            if (not 0 <= current['capture_ns'] - previous['capture_ns'] <= self.options.candidate_max_age_s * 1e9
                                    or not independent_match(previous, frame, point, self.options)):
                                continue
                            if previous['evidence_id'] in visible_peer:
                                used.append(previous['evidence_id'])
                            pairs.append((previous, current))
                    feedback[name] = dict(movement, new_voxels=new_voxels, repeated_view=bool(repeated), peer_matches=sorted(set(used)))
                    timeline.append(dict(event='action_feedback', sim_tick=tick, sim_time_ns=frame.sim_time_ns,
                                         uav_id=name, action_id=action_id, observation_id=frame.key,
                                         position_ned=frame.position.tolist(), detections=found, **feedback[name]))
                if pairs and first_pair is None:
                    first_pair = dict(seconds=time.monotonic()-started, tick=tick,
                                      evidence_ids=[c['evidence_id'] for c in pairs[0]],
                                      point_ned=np.mean([c['point_ned'] for c in pairs[0]], axis=0).tolist())
                match = self.confirm(pairs, tick)
                # Only publish after both decisions. No action can read the future frame from its own tick.
                for name, found in next_clues.items():
                    feedback[name]['new_clues'], committed = clues.publish(found, tick)
                    timeline.extend(dict(event='map_commit', **clue) for clue in committed)
                if match:
                    success_time = time.monotonic() - started
                    timeline.append(dict(event='cross_uav_grounding', **match))
                reward = (.8 if match else 0.) + min(.06, .0002 * covered) - .01 * sum(d is not None for d in decisions.values())
                reward -= .03 * sum(bool(f['blocked']) and f['actor_eligible'] for f in feedback.values())
                steps.append(Transition(decisions, central, value, reward, feedback))
                if match:
                    break
            error = None if not match else float(np.linalg.norm(np.asarray(match['point_ned']) - self.reference['position_ned']))
            correct = (error is not None and error <= self.reference['max_distance_m']
                       and success_time <= self.task.timeout_s)
            if correct:
                capped_time = success_time
            result = dict(first_pair=first_pair, sensor_abort=sensor_abort, safety_violation=violation, correct_localization=bool(correct), confirmation=match, error_m=error,
                          confirmation_seconds=success_time, capped_seconds=capped_time, repeated_searches=repeat_count,
                          attempted_decisions=attempted, ticks=len(steps), elapsed_seconds=time.monotonic()-started)
            # The declared action and time budgets are terminal conditions for this finite search task.
            return Episode(steps, timeline, 0., result)
        finally:
            await asyncio.gather(*(platform.call(name, v.hover) for name, v in platform.vehicles.items()), return_exceptions=True)
            platform.close()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def summarize(results):
    return dict(episodes=len(results), correct=sum(row['correct_localization'] for row in results),
                localization_rate=float(np.mean([row['correct_localization'] for row in results])),
                capped_seconds=float(np.mean([row['capped_seconds'] for row in results])),
                repeated_searches=float(np.mean([row['repeated_searches'] for row in results])))


@contextmanager
def launch_episode(settings, log, scene='CabinLake'):
    # Resetting the packaged multi-vehicle scene through RPC can leave its flight controllers in an invalid state.
    credentials = {BailianDecisionTeacher.key_variable, JevTeacher.key_variable,
                   'DASHSCOPE_API_KEY', 'APEX_PLANNER_API_KEY'}
    simulator_env = {name: value for name, value in os.environ.items() if name not in credentials}
    simulator_env['APEX_SIMULATOR_SETTINGS'] = str(settings.resolve())

    def launch():
        user_dir = Path(log.name).resolve().parent / 'unreal'
        return subprocess.Popen(['bash', str(config.ROOT / 'scripts' / {'CabinLake':'launch_cabinlake.sh', 'Venice':'launch_venice.sh'}[scene]), f'-UserDir={user_dir}'], stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True,
                                env=simulator_env)

    for attempt in range(3):
        process = launch()
        try:
            client = wait_for_simulator(process, timeout=40)
            break
        except (OSError, RuntimeError, TimeoutError):
            stop_simulator(process)
            if attempt == 2:
                raise
    try:
        client.simRunConsoleCommand('t.MaxFPS 20')
        yield
    finally:
        stop_simulator(process)


def compare(task, options, args, settings, teachers, reference):
    detector = Inference(args.detector_device, args.detector_device)
    detector.target_models = detector.dino(args.detector_device)
    report, port = {}, args.port
    for mode in args.modes:
        teacher = teachers.get(mode)
        run = args.output / mode
        run.mkdir()
        controller = FleetMAPPO([uav.uav_id for uav in task.aircraft], args.seed)
        search = AirSimSearch(task, options, detector, controller, reference)
        batch, scores, modes_results = [], {}, []
        trained_decisions, scored_decisions, applied_decisions = 0, 0, 0
        for index in range(args.train_episodes + args.eval_episodes):
            training = index < args.train_episodes
            episode_seed = args.seed + index if training else args.seed + 100_000 + index - args.train_episodes
            episode_id = f'{mode}-{index:04d}'
            episode_dir = run / episode_id
            episode_dir.mkdir()
            # A fresh process gets a fresh RPC port, including while the last connection is winding down.
            with socket.socket() as probe:
                probe.bind(('127.0.0.1', port))
            os.environ['AIRSIM_PORT'] = str(port)
            episode_settings = episode_dir / 'simulator_settings.json'
            write_json(episode_settings, dict(settings, ApiServerPort=port))
            port += 1
            with (episode_dir / 'simulator.log').open('w', encoding='utf-8') as log:
                with launch_episode(episode_settings, log):
                    episode = asyncio.run(search.episode(episode_id, episode_seed, greedy=not training))
            write_json(episode_dir / 'trajectory.json', episode.timeline)
            write_json(episode_dir / 'metrics.json', dict(episode.result, training=training, seed=episode_seed))
            if training:
                trained_decisions += episode.result['attempted_decisions']
                if mode == 'hand':
                    scores.update(hand_scores(episode))
                if teacher is not None:
                    answers = teacher.scores(episode, task.description)
                    write_json(episode_dir / 'teacher_scores.json', [dict(action_id=key, score=value, status=status, model=model)
                                                                    for key, value, status, model in answers])
                    scores.update({key: value for key, value, status, _ in answers if status == 'ok'})
                batch.append(episode)
                if len(batch) == args.episodes_per_update or index + 1 == args.train_episodes:
                    update = controller.update(batch, scores, 0. if mode == 'baseline' else args.teacher_weight)
                    scored_decisions += update['scored']
                    applied_decisions += update['teacher_applied']
                    write_json(episode_dir / 'mappo_update.json', update)
                    print(mode, 'MAPPO update', json.dumps(update), flush=True)
                    batch, scores = [], {}
                    if index + 1 == args.train_episodes:
                        controller.save(run / 'mappo.pt')
                        if teacher is not None and applied_decisions == 0:
                            raise RuntimeError(f'{teacher.provider} supplied too few usable scores for a MAPPO update')
            else:
                modes_results.append(episode.result)
            print(mode, episode_id, 'train' if training else 'eval', json.dumps(episode.result), flush=True)
        report[mode] = dict(summarize(modes_results), training_decisions=trained_decisions,
                            teacher_scored_decisions=scored_decisions, teacher_applied_decisions=applied_decisions)
        write_json(args.output / 'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eval-actor', type=Path, help='Evaluate a saved GRPO actor without training or scoring')
    parser.add_argument('--algorithm', choices=['mappo', 'grpo'], default='grpo')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile', type=Path, default=config.ROOT / 'configs/fleet_cabinlake_hut.json')
    parser.add_argument('--reference', type=Path, default=config.ROOT / 'configs/fleet_cabinlake_hut_reference.json')
    parser.add_argument('--port', type=int, default=41571)
    parser.add_argument('--detector-device', default='cpu')
    parser.add_argument('--appearance', choices=['detector'], help=argparse.SUPPRESS)
    parser.add_argument('--modes', nargs='+', choices=['baseline', 'hand', 'jev', 'bailian'],
                        default=['baseline', 'hand', 'bailian'])
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--seconds', type=float, default=120.)
    parser.add_argument('--train-episodes', type=int, default=4)
    parser.add_argument('--episodes-per-update', type=int, default=4)
    parser.add_argument('--eval-episodes', type=int, default=4)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--teacher-weight', type=float, default=.25)
    parser.add_argument('--jev-model', default='jev-latest')
    args = parser.parse_args()
    if args.eval_actor:
        if args.algorithm != 'grpo' or not args.eval_actor.is_file():
            parser.error('--eval-actor requires an existing GRPO checkpoint')
        args.modes = ['checkpoint']
    if (min(args.steps, args.train_episodes, args.episodes_per_update, args.eval_episodes, args.seconds) <= 0
            or args.seed < 0 or not 0 <= args.teacher_weight <= 1
            or any(mode in ('jev', 'bailian') for mode in args.modes) and args.teacher_weight == 0
            or not 1024 <= args.port <= 65536 - len(args.modes) * (args.train_episodes + args.eval_episodes)
            or len(set(args.modes)) != len(args.modes)):
        parser.error('Invalid experiment options')
    if not args.eval_actor and args.algorithm == 'grpo' and (args.episodes_per_update < 2 or args.train_episodes % args.episodes_per_update):
        parser.error('GRPO needs complete groups of two or more episodes')
    if args.eval_actor:
        args.train_episodes = 0
    task, options = load_profile(args.profile, 2)
    task = replace(task, max_steps_per_uav=args.steps, timeout_s=args.seconds)
    reference = json.loads(args.reference.read_text(encoding='utf-8'))
    if (reference['target_id'] != task.target_id or reference['coordinate_system'] != task.coordinate_system
            or np.asarray(reference['position_ned']).shape != (3,) or not np.isfinite(reference['position_ned']).all()
            or not math.isfinite(reference['max_distance_m']) or reference['max_distance_m'] <= 0):
        parser.error('Reference must describe the same target in scene NED coordinates')
    with ExitStack() as resources:
        teachers = {}
        try:
            for mode, factory in [('jev', lambda: JevTeacher(args.jev_model)), ('bailian', BailianDecisionTeacher)]:
                if mode in args.modes:
                    teacher = teachers[mode] = factory()
                    resources.callback(teacher.close)
        except RuntimeError as error:
            parser.error(str(error))
        run_experiment(parser, args, task, options, reference, teachers)


def run_experiment(parser, args, task, options, reference, teachers):
    os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(args.port))
    with socket.socket() as probe:
        probe.settimeout(.2)
        if probe.connect_ex(('127.0.0.1', args.port)) == 0:
            parser.error('AirSim port is already in use')
    args.output.mkdir(parents=True)
    settings = configure_scene(json.loads((config.ROOT / 'settings.json').read_text()), task, args.port)
    settings['LocalHostIp'] = '127.0.0.1'
    sim_settings = args.output / 'simulator_settings.json'
    write_json(sim_settings, settings)
    write_json(args.output / 'experiment.json', dict(algorithm=args.algorithm, group_size=args.episodes_per_update, assignment=asdict(task), search=asdict(options),
                                                     eval_actor=str(args.eval_actor) if args.eval_actor else None,
                                                     modes=args.modes, training_episodes=args.train_episodes,
                                                     eval_episodes=args.eval_episodes, seed=args.seed,
                                                     detector_device=args.detector_device, appearance='detector',
                                                     reference=reference,
                                                     teacher_weight=args.teacher_weight, jev_model=args.jev_model,
                                                     teacher_models={mode: teacher.model for mode, teacher in teachers.items()}))
    torch.set_num_threads(2)
    runner = compare
    if args.algorithm == 'grpo':
        from uav_search.train_grpo import compare as runner
    print(json.dumps(runner(task, options, args, settings, teachers, reference), indent=2), flush=True)


if __name__ == '__main__':
    main()
