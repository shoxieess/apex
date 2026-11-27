import json
from pathlib import Path

import numpy as np

from uav_search.mission import CandidateTrack, retained_outside_view, safe_ppo_action

PROFILE = json.loads((Path(__file__).resolve().parents[1] / 'configs/complex_search.json').read_text())


def test_distant_radial_objects_cannot_supply_two_views_of_one_target():
    tracker = CandidateTrack(dict(PROFILE, candidate_cluster_radius_m=12))
    positive = {'match':True,'confidence':.95}
    assert not tracker.accept([-.75,70.15,-.83], {'position':[5.29,78.53,-10.05],'yaw_deg':-135.74}, positive)
    assert not tracker.accept([-11.08,68.37,-3.53], {'position':[-4.40,69.34,-11.14],'yaw_deg':166.01}, positive)
    assert len(tracker.views) == 1


def test_strict_verification_requires_material_structure_and_placement():
    from uav_search.mission import parse_verification
    data = {'match':True,'confidence':.95,'reason':'radial shape','needs_closer_view':False}
    assert not parse_verification(json.dumps(data),require_attributes=True)['match']
    data['evidence'] = dict(material_match=True,structure_match=True,placement_match=False)
    assert not parse_verification(json.dumps(data),require_attributes=True)['match']
    data['evidence']['placement_match'] = True
    assert parse_verification(json.dumps(data),require_attributes=True)['match']


def test_verification_singleton_wrapper_and_fail_closed_schema():
    from uav_search.mission import parse_verification
    assert parse_verification('[{"match":true,"confidence":0.9,"reason":"yellow striped surfboard"}]')['match']
    for content in ['[]', '[{}, {}]', '{"match":true}', '{"match":"true","reason":"yes","confidence":1}',
                    '{"match":true,"reason":"yes","confidence":"nan"}', 'not JSON']:
        result = parse_verification(content)
        assert not result['match'] and result['schema_error']


def test_blocked_forward_uses_next_feasible_ppo_action():
    position = np.array([0, 0, -10])
    probabilities = np.array([.7, .1, .08, .06, .04, .02])
    obstacles = np.zeros((40, 40, 10))
    clear = np.full((32, 32), 30.)
    action, *_ = safe_ppo_action(probabilities, position, 0, clear, position, obstacles, PROFILE)
    assert action == 0
    blocked = np.full((32, 32), 3.)
    action, proposed, reason, allowed = safe_ppo_action(probabilities, position, 0, blocked, position, obstacles, PROFILE)
    assert proposed == 0 and action == 1 and not allowed[0]
    assert reason == 'fresh depth obstacle'


def test_fresh_clear_depth_prevents_coarse_voxel_deadlock():
    position = np.array([0, 0, -10])
    probabilities = np.array([.7, .1, .08, .06, .04, .02])
    obstacles = np.ones((40, 40, 10))
    action, *_ = safe_ppo_action(probabilities, position, 0, np.full((32, 32), 30.),
                                position, obstacles, PROFILE)
    assert action == 0


def test_centimetre_hover_overshoot_does_not_block_level_flight():
    start = np.array([0, 0, -10])
    position = np.array([0, 0, -25.03])
    probabilities = np.array([.7, .1, .08, .06, .04, .02])
    action, *_ = safe_ppo_action(probabilities, position, 0, np.full((32, 32), 30.),
                                start, np.zeros((40, 40, 10)), PROFILE)
    assert action == 0


def test_accumulated_altitude_drift_recovers_instead_of_turning_forever():
    start = np.array([0, 0, -10])
    position = np.array([0, 0, -25.6])
    probabilities = np.array([.7, .1, .08, .06, .04, .02])
    action, proposed, reason, feasible = safe_ppo_action(probabilities, position, 0,
        np.full((32, 32), 30.), start, np.zeros((40, 40, 10)), PROFILE)
    assert action == 5 and feasible[5] and proposed == 0
    assert reason == 'restore altitude envelope'


def test_repeated_view_and_mismatched_object_cannot_confirm_target():
    tracker = CandidateTrack(PROFILE)
    view = {'position': [0, 0, -10], 'yaw_deg': 0}
    assert tracker.should_inspect([10, 0, 0], view)
    assert not tracker.accept([10, 0, 0], view, {'match': False, 'confidence': .99})
    assert not tracker.should_inspect([10, 0, 0], view)
    assert len(tracker.views) == 0
    second = {'position': [4, 0, -10], 'yaw_deg': 0}
    assert tracker.should_inspect([10, 0, 0], second)
    assert not tracker.accept([10, 0, 0], second, {'match': True, 'confidence': .9})
    third = {'position': [8, 0, -10], 'yaw_deg': 0}
    assert tracker.should_inspect([10, 0, 0], third)
    assert tracker.accept([10, 0, 0], third, {'match': True, 'confidence': .9})


def test_unrelated_candidate_cluster_resets_confirmations():
    tracker = CandidateTrack(PROFILE)
    view = {'position': [0, 0, -10], 'yaw_deg': 0}
    tracker.should_inspect([10, 0, 0], view)
    tracker.accept([10, 0, 0], view, {'match': True, 'confidence': .9})
    assert tracker.should_inspect([-30, 0, 0], view)
    assert not tracker.views


def test_rejected_neighbour_does_not_hide_target_in_same_frame():
    tracker = CandidateTrack(PROFILE)
    view = {'position': [0, 0, -20], 'yaw_deg': 0}
    assert tracker.should_inspect([10, 0, 0], view)
    tracker.accept([10, 0, 0], view, {'match': False, 'confidence': .99})
    assert tracker.should_inspect([10, 4, 0], view)
    assert not tracker.accept([10, 4, 0], view, {'match': True, 'confidence': .95})
    assert len(tracker.views) == 1


def test_memory_retention_requires_current_values_and_outside_view():
    initial = np.zeros((40, 40, 10), bool)
    initial[10, 20, 5] = True  # Behind camera pointing along +X.
    initial[25, 20, 5] = True  # In front of camera.
    current = np.zeros((40, 40, 10, 2))
    current[..., 0] = initial
    assert retained_outside_view(initial, current, [0, 0, -10], 0, [0, 0, -10]) == 1
    current[10, 20, 5, 0] = 0
    assert retained_outside_view(initial, current, [0, 0, -10], 0, [0, 0, -10]) == 0


def test_semantic_heading_uses_observed_memory_and_avoids_revisited_landmarks():
    from uav_search.mission import semantic_scan_goal
    memory = np.zeros((40, 40, 10, 2))
    memory[25, 23, 4, 0] = .9
    memory[30, 30, 4, 0] = .8
    position = [0, 0, -10]
    first = semantic_scan_goal(memory, position, position, [])
    assert first['point'][:2] == [27.5, 17.5]
    second = semantic_scan_goal(memory, position, position, [first['point']])
    assert second['point'][:2] == [52.5, 52.5]
    assert semantic_scan_goal(np.zeros_like(memory), position, position, []) is None


def test_weak_context_fallback_uses_only_observed_unvisited_regions():
    from uav_search.mission import semantic_scan_goal
    memory = np.zeros((40, 40, 10, 2))
    memory[25, 23, 4, 0] = .2
    position = [0, 0, -10]
    assert semantic_scan_goal(memory, position, position, []) is None
    region = semantic_scan_goal(memory, position, position, [], threshold=.1)
    assert region['point'][:2] == [27.5, 17.5]
    assert semantic_scan_goal(memory, position, position, [region['point']], threshold=.1) is None
    assert semantic_scan_goal(np.zeros_like(memory), position, position, [], threshold=.1) is None
