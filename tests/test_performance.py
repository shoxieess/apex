import numpy as np
import pytest
import airsim

from uav_search.performance import navigation_metrics
from uav_search.mission import safe_ppo_action
from test_mission import PROFILE


def samples(points, collided=False):
    return [{'position': p, 'time': i*.1, 'collision': collided and i == len(points)-1,
             'collision_timestamp': 42 if collided else 0} for i, p in enumerate(points)]


def test_completion_needs_confirmation_distance_and_collision_free():
    points = [[0,0,-10], [5,0,-10], [10,0,-5]]
    good = navigation_metrics(samples(points), np.array([10,0,0]), 15, True)
    assert good['task_complete'] and good['navigation_error_m'] == 5
    assert good['actual_path_length_m'] == pytest.approx(5+np.sqrt(50))
    assert not navigation_metrics(samples(points), np.array([10,0,0]), 15, False)['task_complete']
    assert not navigation_metrics(samples(points, True), np.array([10,0,0]), 15, True)['task_complete']
    assert not navigation_metrics(samples(points), np.array([50,0,0]), 15, True)['task_complete']


def test_path_uses_full_curve_not_endpoint_distance():
    result = navigation_metrics(samples([[0,0,0], [0,5,0], [5,5,0], [5,0,0]]), np.array([5,0,0]), 5, True)
    assert result['actual_path_length_m'] == 15
    assert result['spl_reference'] == pytest.approx(1/3)


def test_latched_contact_timestamps_are_not_independent_collisions():
    data = samples([[0,0,0], [1,0,0], [1,0,0], [1,0,0]])
    for i in range(1,4):
        data[i].update(collision=True, collision_timestamp=i)
    result = navigation_metrics(data, np.array([10,0,0]), 10, False)
    assert result['collision_events'] == 1
    assert result['collision_timestamps_observed'] == 3
    assert result['collision_event_count_is_lower_bound']


def test_absent_geodesic_reference_is_not_replaced_with_a_fake_spl():
    result = navigation_metrics(samples([[0,0,-5], [10,0,-5]]), np.array([10,0,0]), None, True)
    assert result['task_complete']
    assert result['spl_reference'] is None
    assert result['spl_euclidean_proxy'] > 0


def test_tilted_camera_tests_world_flight_corridor():
    pos = np.array([0,0,-15])
    probabilities = [.7, .1, .08, .06, .04, .02]
    camera = airsim.Vector3r(*pos)
    orientation = airsim.to_quaternion(np.radians(-25), 0, 0)
    clear = np.full((64,64), 25.)
    action, *_ = safe_ppo_action(probabilities, pos, 0, clear, pos,
        np.zeros((40,40,10)), PROFILE, camera, orientation)
    assert action == 0
    blocked = np.full((64,64), 4.)
    action, *_ = safe_ppo_action(probabilities, pos, 0, blocked, pos,
        np.zeros((40,40,10)), PROFILE, camera, orientation)
    assert action != 0


def test_low_altitude_descent_checks_observed_vertical_obstacles():
    pos = np.array([0.,0.,-10.])
    profile = dict(PROFILE, flight_z_limits=[-25,-5], vertical_obstacle_guard=True)
    obstacles = np.zeros((40,40,10))
    probabilities = [.01,.2,.2,.2,.01,.38]
    depth = np.full((32,32),25.)
    _, _, _, allowed = safe_ppo_action(probabilities,pos,0,depth,pos,obstacles,profile)
    assert allowed[5]
    obstacles[20,20,5] = 1
    action, _, _, allowed = safe_ppo_action(probabilities,pos,0,depth,pos,obstacles,profile)
    assert not allowed[5] and action != 5


def test_city_rooftop_clearance_uses_a_separate_vertical_map_margin():
    start = np.array([64.,83.,-10.])
    position = np.array([64.,83.,-20.83])
    profile = dict(PROFILE, flight_z_limits=[-32,-5], vertical_boundary_margin_cells=.5)
    action, _, _, allowed = safe_ppo_action([.02,.02,.02,.02,.90,.02],position,0,np.full((32,32),25.),
        start,np.zeros((40,40,10)),profile)
    assert allowed[4] and action == 4
