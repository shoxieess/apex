from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace

import airsim
import numpy as np
import pytest

from uav_search.fleet_airsim import DepthView, Vehicle, corridor_blocker
from uav_search.fleet_contracts import ExecutionDirective, FleetPorts, TaskCancel
from uav_search.fleet_memory import FleetMemory
from uav_search.fleet_inbox import submit_message
from uav_search.fleet_search import FleetSearch, approach_goal, independent_match, load_profile
from uav_search.to_map_numpy import depth_image_to_world_points


@pytest.fixture
def profile():
    return load_profile(Path(__file__).resolve().parents[1] / 'configs/fleet_cabinlake_hut.json')


def test_overlapping_partitions_cannot_be_launched(profile):
    task, _ = profile
    first, second = task.aircraft
    with pytest.raises(ValueError, match='Partitions'):
        replace(task, aircraft=(first, replace(second, region_xy=(-54, 185, -27, 213))))


def test_planner_and_rsi_commands_have_separate_authority(profile):
    task, _ = profile
    events = []
    ports = FleetPorts(events.append)
    expiry = time.time() + 60
    assert ports.submit('planner-1', task).accepted
    assert ports.submit('planner-1', task).accepted
    assert ports.submit('planner-2', task).reason == 'stale_revision'
    assert ports.directive(ExecutionDirective('rsi-1', task.key, 'pause', 'diagnosis', expiry)).accepted
    assert ports.paused and not ports.cancelled
    revised = replace(task, task_revision=2)
    assert ports.submit('planner-3', revised).accepted
    assert ports.assignment is task and ports.pending_revision == ('planner-3', revised)
    assert ports.submit('planner-pending', replace(task, task_revision=3)).reason == 'revision_pending'
    ports.resolve_revision(True, 'safe handoff')
    assert ports.paused and ports.assignment is revised
    assert not ports.directive(ExecutionDirective('rsi-2', task.key, 'cancel', 'unsupported', expiry)).accepted
    assert ports.directive(ExecutionDirective('rsi-3', revised.key, 'resume', 'cleared', expiry)).accepted
    assert not ports.paused
    assert ports.directive(TaskCancel('rsi-4', revised.key, 'wrong channel', expiry)).reason == 'invalid_command_type'
    assert not ports.cancelled
    assert not ports.cancel(TaskCancel('planner-4', revised.key, 'too late', expiry - 120)).accepted
    assert ports.cancel(TaskCancel('planner-5', revised.key, 'end run', expiry)).accepted
    assert ports.cancelled and len(events) == 11
    assert ports.events_after(10) == events[10:]
    ports.finish({'status': 'cancelled', 'run_id': ports.run_id})
    assert events[-1]['kind'] == 'task_result' and events[-1]['run_id'] == ports.run_id


def test_vehicle_frames_share_voxels_and_reject_late_writes(profile):
    task, _ = profile
    memory = FleetMemory(task)
    rays = []
    for aircraft in task.aircraft:
        vehicle = Vehicle(aircraft, task.cruise_z, -30)
        world = vehicle.world(airsim.Vector3r(0, 0, task.cruise_z))
        np.testing.assert_allclose(world, [*aircraft.spawn_ned[:2], task.cruise_z])
        depth = np.full((32, 32), 30., dtype=np.float32)
        # Overlapping forward frustums from two different AirSim local origins.
        view = DepthView(depth, airsim.Vector3r(*world), airsim.Quaternionr(), 90.)
        frame = SimpleNamespace(uav_id=aircraft.uav_id, target=view, forward=view, sequence=2, captured_at=50.)
        assert memory.update_geometry(task.key, frame)
        assert not memory.update_geometry(task.key, frame)
        assert not memory.update_geometry(task.key, SimpleNamespace(uav_id=aircraft.uav_id, sequence=1))
        assert memory.update_semantics(task.key, frame, [np.ones_like(depth)], [.8])
        rays.append(memory.snapshot(aircraft.uav_id, 50., include_peers=False).explored)
    fused = memory.snapshot(task.aircraft[0].uav_id, 50.)
    assert np.count_nonzero(rays[0] & rays[1]) > 0
    assert fused.peer_only_voxels > 0 and fused.version == 4
    np.testing.assert_array_equal(fused.explored, rays[0] | rays[1])
    assert fused.occupied.any() and fused.attraction[..., 0].any()
    assert not memory.snapshot(task.aircraft[0].uav_id, 200.).occupied.any()
    assert not memory.snapshot(task.aircraft[0].uav_id, 201.).attraction[..., 0].any()
    old_key = task.mission_id, task.task_id, 0
    assert not memory.update_semantics(old_key, SimpleNamespace(uav_id=task.aircraft[0].uav_id, sequence=3), [], [])


def test_review_requires_different_vehicle_separated_camera_and_same_point(profile):
    _, options = profile
    opening = dict(uav_id='A', observation_id='A-1', point_ned=[2., 4., 0.], camera_ned=[0., 0., -12.])
    frame = SimpleNamespace(uav_id='B', key='B-1', target=SimpleNamespace(position=airsim.Vector3r(0, 20, -12)))
    assert independent_match(opening, frame, [3., 5., 0.], options)
    assert not independent_match(opening, frame, [12., 5., 0.], options)
    frame.target.position = airsim.Vector3r(0, 1, -12)
    assert not independent_match(opening, frame, [3., 5., 0.], options)
    frame.target.position = airsim.Vector3r(0, 20, -12)
    frame.uav_id = 'A'
    assert not independent_match(opening, frame, [3., 5., 0.], options)
    assert independent_match(opening, frame, [3., 5., 0.], options, allow_same_uav=True)
    frame.key = opening['observation_id']
    assert not independent_match(opening, frame, [3., 5., 0.], options, allow_same_uav=True)


def test_partition_handoff_requires_current_pose_and_reserves_parked_aircraft(profile):
    original, _ = profile
    runner = FleetSearch.__new__(FleetSearch)
    runner.started_at = time.monotonic()
    runner.vehicles = {aircraft.uav_id: SimpleNamespace(aircraft=aircraft) for aircraft in original.aircraft}
    runner.faults = {}
    runner.revision_holds = {aircraft.uav_id: ('rev', aircraft.spawn_ned) for aircraft in original.aircraft}
    first, second = original.aircraft
    runner.revision_holds[first.uav_id] = ('rev', [-46, 181, -12])
    outside = replace(original, task_revision=2, aircraft=(replace(first, region_xy=(-44, 173, -27, 189)), second))
    assert runner.validate_revision(outside) == 'vehicle_outside_revised_partition'
    expanding = replace(original, task_revision=2, aircraft=(replace(first, region_xy=(-54, 173, -27, 205)),))
    assert runner.validate_revision(expanding) == 'conflict_with_parked_vehicle_partition'
    assert runner.validate_revision(replace(original, task_revision=2, aircraft=(first,))) is None


def test_isolated_map_stays_frozen_and_revision_clears_old_semantics(profile):
    task, _ = profile
    memory = FleetMemory(task)
    a, b = [aircraft.uav_id for aircraft in task.aircraft]
    memory.local[b].explored[1, 0, 0] = True
    memory.local[b].depth_sequence = 1
    memory.local[b].attraction[1, 0, 0] = .8
    memory.local[b].semantic_depth[1, 0, 0] = 4.
    assert memory.set_sharing(b, False)
    memory.local[a].explored[2, 0, 0] = True
    memory.local[b].explored[3, 0, 0] = True
    memory.local[b].depth_sequence = 2
    assert memory.snapshot(a, 1).explored[1, 0, 0] and not memory.snapshot(a, 1).explored[3, 0, 0]
    assert not memory.snapshot(b, 1).explored[2, 0, 0] and memory.snapshot(b, 1).explored[3, 0, 0]
    memory.revise((*task.key[:2], 2))
    assert not memory.snapshot(a, 1).attraction[..., 0].any()
    assert memory.set_sharing(b, True)
    assert memory.snapshot(a, 1).sources[b]['depth'] == 2 and memory.snapshot(a, 1).explored[3, 0, 0]


def test_two_clear_observations_release_source_occupancy_and_peer_conflict_wins(profile):
    task, _ = profile
    memory = FleetMemory(task)
    a, b = [aircraft.uav_id for aircraft in task.aircraft]
    pose = airsim.Vector3r(-37., 181., -12.)
    orientation = airsim.Quaternionr()
    initial = np.full((7, 7), np.nan, dtype=np.float32)
    initial[2, 2] = 12.
    hit = depth_image_to_world_points(initial, 90., pose, orientation)[2 * 7 + 2]
    voxel = tuple(memory.grid(hit))
    for sequence, distance in enumerate((12., 35., 35.), 1):
        depth = initial.copy()
        depth[2, 2] = distance
        view = DepthView(depth, pose, orientation, 90.)
        frame = SimpleNamespace(uav_id=a, target=view, forward=view, sequence=sequence, captured_at=float(sequence))
        assert memory.update_geometry(task.key, frame)
        snapshot = memory.snapshot(a, float(sequence))
        assert bool(snapshot.occupied[voxel]) == (sequence < 3)
        assert bool(snapshot.known_free[voxel]) == (sequence == 3)
    memory.local[b].occupied_at[voxel] = 4.
    assert memory.snapshot(a, 4.).occupied[voxel] and not memory.snapshot(a, 4.).known_free[voxel]
    assert not memory.snapshot(a, 250.).known_free[voxel]


def test_approach_goal_retains_partition_margin_and_rejects_unreachable_target(profile):
    task, _ = profile
    first = replace(task.aircraft[0], region_xy=(-66, 173, -27, 189))
    position = np.array([-36., 181., -12.5])
    target = np.array([-60., 192.5, -5.5])
    waypoint = approach_goal(first, position, target, position[2], 10.)
    assert first.contains(waypoint, margin=2.) and waypoint[2] == position[2]
    assert np.linalg.norm(waypoint - target) < 10.
    assert waypoint[0] == target[0] and waypoint[1] == 187.
    assert approach_goal(first, position, target, position[2], 6.) is None


def test_local_adapter_does_not_accept_planner_cancel_as_rsi(profile):
    task, _ = profile
    ports = FleetPorts(lambda event: None)
    ports.activate(task)
    message = dict(schema_version=1, source='rsi', kind='TaskCancel', command_id='cancel', task_key=task.key,
                   reason='wrong source', expires_at=time.time() + 30)
    with pytest.raises(ValueError, match='not allowed'):
        submit_message(ports, message)
    assert not ports.cancelled
    message.update(kind='ExecutionDirective', action='request_review', observation_id='A-1', uav_id='B')
    assert submit_message(ports, message).accepted and ports.review_request.uav_id == 'B'


def test_rsi_pause_can_target_one_aircraft(profile):
    task, _ = profile
    ports = FleetPorts(lambda event: None)
    ports.activate(task)
    expiry = time.time() + 30
    assert ports.directive(ExecutionDirective('hold-a', task.key, 'pause', 'check', expiry, uav_id='A')).accepted
    assert ports.is_paused('A') and not ports.is_paused('B')
    assert ports.directive(ExecutionDirective('hold-all', task.key, 'pause', 'check', expiry)).accepted
    assert ports.directive(ExecutionDirective('resume-a', task.key, 'resume', 'check', expiry, uav_id='A')).accepted
    assert ports.is_paused('A') and ports.is_paused('B')
    assert ports.directive(ExecutionDirective('resume-all', task.key, 'resume', 'check', expiry)).accepted
    assert not ports.is_paused('A') and not ports.is_paused('B')


def test_fresh_forward_depth_checks_motion_corridor():
    depth = np.full((64, 64), 100.)
    start = np.zeros(3)
    end = np.array([4., 0, 0])
    view = DepthView(depth, airsim.Vector3r(), airsim.Quaternionr(), 90.)
    assert corridor_blocker(view, start, end) is None
    assert corridor_blocker(view, start, np.array([0, 4., 0])) == 'movement_outside_camera_heading'
    depth[29:35, 29:35] = 2.
    assert corridor_blocker(view, start, end) == 'depth_obstacle_in_corridor'
    depth[:] = np.nan
    assert corridor_blocker(view, start, end) == 'invalid_forward_depth'
