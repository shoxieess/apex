"""Execute UAV task DAGs in AirSim with isolated per-aircraft PPO workers."""

import asyncio
from collections import deque
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from uav_search.config import ACTION_MODEL_PATH, STATS_PATH
from uav_search.fleet_airsim import VehicleContact, heading_error
from uav_search.fleet_contracts import FleetPorts
from uav_search.fleet_memory import SHAPE
from uav_search.fleet_policy import FleetPolicy
from uav_search.fleet_search import FleetSearch, bearing, independent_match, save_visual_evidence
from uav_search.global_planner import dispatch_ready, record_feedback, write_json


async def takeoff(pilot, name, vehicle):
    try:
        position = await pilot.rpc(name, vehicle.start)
        if not vehicle.aircraft.contains(position):
            pilot.safety_breach = True
            raise RuntimeError('Takeoff ended outside the assigned partition')
        pilot.positions[name] = position
        pilot.airborne.add(name)
        pilot.ports.emit('vehicle_ready', uav_id=name, vehicle_name=vehicle.name, position_ned=position.tolist())
    except Exception as error:
        if isinstance(error, VehicleContact):
            pilot.collisions.add(name)
        pilot.fault(name, str(error))


async def find_target(pilot, message, frame, target, directory, *, source=None, attraction=None, search_region=None):
    name = frame.uav_id
    step_id = message['step_id']
    options = pilot.options
    proposals = await asyncio.get_running_loop().run_in_executor(
        pilot.detection_pool, pilot.inference.detect, frame, target, options,
    )
    pilot.ports.emit('dag_detection', uav_id=name, step_id=step_id, observation_id=frame.key, proposals=[
        dict(point_ned=proposal['point'], confidence=proposal['confidence'], label=proposal['detector_phrase'])
        for proposal in proposals])
    if source:
        proposals.sort(key=lambda p: np.linalg.norm(np.asarray(p['point']) - source['point_ned']))
    else:
        camera = frame.target.position.to_numpy_array()
        proposals.sort(key=lambda p: np.linalg.norm(np.asarray(p['point']) - camera))
    for proposal in proposals:
        point = np.asarray(proposal['point'])
        if not np.isfinite(point).all() or (search_region and not search_region.contains(point)):
            continue
        voxel = pilot.memory.grid(point)
        if not pilot.memory.bounded(voxel):
            continue
        if source and (frame.sim_time_ns <= source['capture_ns'] or not independent_match(source, frame, point, options)):
            continue
        if pilot.dispatch_blocked(name) or time.monotonic() - frame.captured_at >= options.candidate_max_age_s:
            break
        oldest = min(frame.captured_at, source['captured_monotonic']) if source else frame.captured_at
        if time.monotonic() - oldest < options.candidate_max_age_s:
            if attraction is not None:
                # The target map belongs to this DAG node and is never fused into the fleet geometry.
                attraction[tuple(voxel)] = (proposal['confidence'],
                                           np.linalg.norm(point - frame.target.position.to_numpy_array()))
            return save_visual_evidence(pilot.output, directory, frame, proposal)
    return None


async def verify_node(pilot, message, target, directory):
    root = pilot.output.resolve()
    path = (root / message['candidate_ref']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Candidate evidence must belong to this mission')
    origin = json.loads(path.read_text(encoding='utf-8'))
    source = origin.get('candidate')
    if (origin['dispatch_id'] != f"{message['mission_id']}:{message['candidate_from']}"
            or origin['status'] != 'succeeded' or not source or source['uav_id'] == message['uav_id']
            or not 0 < source['detector_confidence'] <= 1):
        raise ValueError('Cross-UAV verification needs a valid candidate from the dispatched source')
    name = message['uav_id']
    vehicle = pilot.vehicles[name]
    position, _ = await pilot.rpc(name, vehicle.state)
    azimuth = bearing(position, np.asarray(source['point_ned']))
    for offset in (0, -16, 16):
        if (pilot.dispatch_blocked(name)
                or time.monotonic() - source['captured_monotonic'] >= pilot.options.candidate_max_age_s):
            break
        heading = (azimuth + offset + 180) % 360 - 180
        await pilot.rpc(name, vehicle.face, heading)
        frame = await pilot.capture(name)
        if not vehicle.aircraft.contains(frame.position) or abs(heading_error(frame.yaw_deg, heading)) > 8:
            continue
        observed = await find_target(pilot, message, frame, target, directory, source=source)
        if observed:
            gap = float(np.linalg.norm(np.subtract(observed['point_ned'], source['point_ned'])))
            baseline = float(np.linalg.norm(np.subtract(observed['camera_ned'], source['camera_ned'])))
            pilot.ports.emit('cross_uav_confirmed', uav_id=name, step_id=message['step_id'], source_uav_id=source['uav_id'],
                             source_observation=source['observation_id'], review_observation=observed['observation_id'],
                             point_separation_m=gap, camera_baseline_m=baseline)
            return dict(source=source, reviewer=observed, point_separation_m=gap, camera_baseline_m=baseline)
    raise RuntimeError('No independent, spatially consistent visual confirmation before the deadline')


async def execute_node(pilot, message, *, search_region=None):
    name, step_id = message['uav_id'], message['step_id']
    vehicle = pilot.vehicles[name]
    action = message['action']
    searching = action == 'search_area'
    reviewing = action == 'verify_candidate'
    required = message.get('moves', 1)
    event = {'survey_area': 'survey', 'search_area': 'search', 'verify_candidate': 'verify'}[action]
    evidence_dir = pilot.output / event / name / step_id
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = []
    result = dict(dispatch_id=message['dispatch_id'], step_id=step_id, uav_id=name,
                  vehicle_name=vehicle.name, action=action, status='failed', evidence=evidence)
    pilot.ports.begin_dispatch(name, message['dispatch_id'])
    pilot.ports.emit(f'{event}_started', uav_id=name, step_id=step_id, dispatch_id=message['dispatch_id'])
    try:
        if message['vehicle_name'] != vehicle.name or name not in pilot.airborne or pilot.dispatch_blocked(name):
            raise RuntimeError('UAV is unavailable for the DAG assignment')
        if action != 'survey_area':
            target = replace(pilot.task, description=message['target_description'],
                             detector_labels=tuple(message['detector_labels']))
        if reviewing:
            result['confirmation'] = await verify_node(pilot, message, target, evidence_dir)
            result['status'] = 'succeeded'
        else:
            result['required_moves'] = required
            frame = await pilot.capture(name)
            region = search_region or vehicle.aircraft
            if search_region and not region.contains(frame.position):
                raise RuntimeError('The UAV has not reached its assigned APEX search area')
            attraction = np.zeros((*SHAPE, 2), dtype=np.float32) if searching else None
            policy_task = dict(step_id=step_id, dispatch_id=message['dispatch_id'],
                               target_description=message.get('target_description'))
            candidate = (await find_target(pilot, message, frame, target, evidence_dir, attraction=attraction,
                                           search_region=search_region)
                         if searching else None)
            require_candidate = searching and message.get('require_candidate', True)
            previous, blocked = deque(maxlen=1), deque(maxlen=4)
            for _ in range(message['constraints']['max_steps']):
                if pilot.dispatch_blocked(name):
                    break
                before = pilot.moves[name]
                earlier_stamp = frame.sim_time_ns
                frame = await pilot.search(name, vehicle, frame, previous, blocked,
                                           task_attraction=attraction, policy_task=policy_task,
                                           search_region=search_region)
                if pilot.moves[name] == before:
                    continue
                valid_depth = np.isfinite(frame.target.depth) & (frame.target.depth > 0)
                if not valid_depth.any() or frame.sim_time_ns <= earlier_stamp or not region.contains(frame.position):
                    raise RuntimeError('Post-movement RGB-D is invalid or outside the assigned partition')
                stem = evidence_dir / frame.key
                stem.with_suffix('.png').write_bytes(frame.png)
                np.save(stem.with_suffix('.npy'), frame.target.depth, allow_pickle=False)
                evidence.append(dict(observation_id=frame.key, capture_ns=frame.sim_time_ns,
                                     position_ned=frame.position.tolist(), valid_depth_pixels=int(valid_depth.sum()),
                                     rgb=str(stem.with_suffix('.png').relative_to(pilot.output)),
                                     depth=str(stem.with_suffix('.npy').relative_to(pilot.output))))
                if searching and (not candidate or time.monotonic() - candidate['captured_monotonic'] >= pilot.options.candidate_max_age_s):
                    attraction.fill(0.)
                    candidate = await find_target(pilot, message, frame, target, evidence_dir, attraction=attraction,
                                                  search_region=search_region)
                if len(evidence) >= required and (candidate or not require_candidate) and not pilot.dispatch_blocked(name):
                    result['status'] = 'succeeded'
                    break
            if searching:
                result['candidate'] = candidate
                result['search_outcome'] = 'candidate_found' if candidate else 'no_match'
            if result['status'] == 'failed':
                result['reason'] = pilot.faults.get(name) or 'Search or movement requirements were not completed in budget'
    except Exception as error:
        if isinstance(error, VehicleContact):
            pilot.collisions.add(name)
            pilot.fault(name, str(error))
        result['reason'] = str(error)
    finally:
        pilot.ports.end_dispatch(name, message['dispatch_id'])
    reference = evidence_dir / 'result.json'
    write_json(reference, result)
    pilot.ports.emit(f'{event}_finished', uav_id=name, step_id=step_id, dispatch_id=message['dispatch_id'],
                     status=result['status'], evidence_count=len(evidence), reason=result.get('reason'),
                     candidate_found=bool(result.get('candidate')))
    return result, str(reference.relative_to(pilot.output))


async def execute_apex_search(pilot, assignment):
    """Run a search_target assignment on the active AirSim fleet and return a mission receipt."""
    from uav_search.mission_planner import SCHEMA_VERSION, rectangle
    from uav_search.global_planner import node_id

    name, step_id = assignment['platform_id'], assignment['step_id']
    if (assignment['schema_version'] != SCHEMA_VERSION or assignment['action'] != 'search_target'
            or assignment['executor'] != 'apex' or assignment['mission_id'] != pilot.task.mission_id
            or assignment['dispatch_id'] != f"{pilot.task.mission_id}:{step_id}" or not node_id(step_id)
            or assignment['coordinate_system'] != pilot.task.coordinate_system or name not in pilot.vehicles):
        raise ValueError('APEX search assignment does not match the active fleet')
    vehicle = pilot.vehicles[name]
    inputs = assignment['inputs']
    region_xy = inputs['search_area']['region_xy']
    if not (rectangle(region_xy) and vehicle.aircraft.contains(region_xy[:2])
            and vehicle.aircraft.contains(region_xy[2:])):
        raise ValueError('APEX search area is outside the platform flight partition')
    region = replace(vehicle.aircraft, region_xy=tuple(region_xy))
    message = dict(uav_id=name, vehicle_name=vehicle.name, step_id=step_id, action='search_area',
                   dispatch_id=assignment['dispatch_id'], target_description=inputs['target_description'],
                   detector_labels=[' '.join(label.replace('_', ' ').lower().split())
                                    for label in inputs['detector_labels']],
                   constraints=dict(max_steps=pilot.task.max_steps_per_uav))
    result, reference = await execute_node(pilot, message, search_region=region)
    receipt = {field: assignment[field] for field in ('schema_version', 'dispatch_id', 'step_id', 'platform_id')}
    receipt.update(status=result['status'], outputs={})
    if result['status'] == 'succeeded':
        candidate = result['candidate']
        observed_at = time.time() - (time.monotonic() - candidate['captured_monotonic'])
        receipt['outputs']['localization'] = dict(
            position=candidate['point_ned'], coordinate_system=assignment['coordinate_system'],
            observed_at=observed_at, evidence_ref=str((pilot.output / reference).resolve()))
    else:
        receipt['reason'] = result.get('reason') or 'APEX search ended without a valid localization'
    return receipt


async def fly_dag(pilot):
    pilot.started_at = time.monotonic()
    pilot.deadline = pilot.started_at + pilot.task.timeout_s
    pilot.ports.progress('starting', uav_ids=list(pilot.vehicles))
    monitor = asyncio.create_task(pilot.monitor())
    running = {}
    try:
        await asyncio.gather(*(takeoff(pilot, name, vehicle) for name, vehicle in pilot.vehicles.items()))
        pilot.ports.progress('executing_dag', uav_ids=sorted(pilot.airborne))
        while True:
            status = dispatch_ready(pilot.output)
            # Read the persisted mailboxes, including roots published before the simulator started.
            for path in sorted((pilot.output / 'dispatch').glob('*/*.json')):
                if status['states'].get(path.stem) == 'dispatched' and path.stem not in running:
                    message = json.loads(path.read_text(encoding='utf-8'))
                    running[path.stem] = asyncio.create_task(execute_node(pilot, message))
            if not running:
                return status
            done, _ = await asyncio.wait(running.values(), return_when=asyncio.FIRST_COMPLETED)
            for step_id, job in list(running.items()):
                if job in done:
                    outcome, reference = job.result()
                    record_feedback(pilot.output, outcome['uav_id'], step_id, outcome['status'], reference)
                    pilot.ports.emit('dag_feedback', uav_id=outcome['uav_id'], step_id=step_id,
                                     status=outcome['status'], artifact_ref=reference)
                    del running[step_id]
    finally:
        await asyncio.gather(*running.values(), return_exceptions=True)
        for name, vehicle in pilot.vehicles.items():
            try:
                await pilot.rpc(name, vehicle.hover)
            except Exception as error:
                pilot.fault(name, f'hover failed: {error}')
        pilot.monitor_done = True
        await monitor
        pilot.platform.close()
        for pool in (pilot.monitor_pool, pilot.detection_pool, pilot.semantic_pool):
            pool.shutdown()


def run_dag(task, options, output, plan, *, detector_device='cpu'):
    task = replace(task, mission_id=plan['mission_id'], task_id='flight-dag')
    with (output / 'fleet_events.jsonl').open('x', encoding='utf-8', buffering=1) as log:
        ports = FleetPorts(lambda event: log.write(json.dumps(event, ensure_ascii=False) + '\n'))
        ports.activate(task)
        fleet_policy = FleetPolicy(uav.uav_id for uav in task.aircraft)
        pilot = FleetSearch(task, options, output, ports, detector_device=detector_device, semantic_mapping=False,
                           fleet_policy=fleet_policy)
        weights = Path(ACTION_MODEL_PATH)
        normalization = Path(STATS_PATH)
        policy = dict(mode='per_uav_process', device='cpu',
                      weights=weights.name, weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                      normalization=normalization.name,
                      normalization_sha256=hashlib.sha256(normalization.read_bytes()).hexdigest())
        async def run():
            policy['workers'] = await fleet_policy.start()
            policy['load_count'] = len(policy['workers'])
            ports.emit('ppo_workers_loaded', **policy)
            return await fly_dag(pilot)

        try:
            status = asyncio.run(run())
        finally:
            fleet_policy.close()
        complete = (all(state == 'succeeded' for state in status['states'].values())
                    and not pilot.faults and not pilot.collisions and not pilot.safety_breach)
        result = dict(status='completed' if complete else 'failed', mission_id=plan['mission_id'],
                      planner_model=plan['model'], node_states=status['states'], aircraft_moves=pilot.moves,
                      policy=policy, faults=pilot.faults, collisions=sorted(pilot.collisions),
                      minimum_separation_m=pilot.minimum_distance if math.isfinite(pilot.minimum_distance) else None,
                      map_version=pilot.memory.version)
        write_json(output / 'dag_flight_result.json', result)
        ports.finish(result)
        return result
