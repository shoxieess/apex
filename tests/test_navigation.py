import airsim
import numpy as np
import pytest

from uav_search.api_test import parse_object_scores
from uav_search.to_map_test import to_map_xyz
from uav_search.to_map_numpy import depth_image_to_world_points
from uav_search.action_model_inputs_test import obstacle_update, map_input_preparation
from uav_search.map_updating_numpy import map_update, map_update_simple


@pytest.mark.parametrize("yaw", [0, np.pi / 2, np.pi, -np.pi / 2])
def test_depth_projection_matches_ned_camera(yaw):
    position = airsim.Vector3r(10, -5, -8)
    orientation = airsim.to_quaternion(0, 0, yaw)
    depth = np.full((4, 6), 12, dtype=np.float32)
    points = depth_image_to_world_points(depth, 90, position, orientation).reshape(4, 6, 3)
    expected_center = position.to_numpy_array() + np.array([12 * np.cos(yaw), 12 * np.sin(yaw), 0])
    np.testing.assert_allclose(points[2, 3], expected_center, atol=1e-5)
    for v, u in [(0, 0), (2, 3), (3, 5)]:
        np.testing.assert_allclose(points[v, u], to_map_xyz(v, u, 12, depth.shape, 90, position, orientation), atol=1e-5)


@pytest.mark.parametrize("update", [map_update, map_update_simple])
def test_attraction_keeps_closest_observation(update):
    attraction = np.zeros((40, 40, 10, 2), np.float32)
    attraction[..., 1] = -1
    exploration = np.zeros((40, 40, 10), np.float32)
    start = airsim.Vector3r(0, 0, 0)
    orientation = airsim.to_quaternion(0, 0, 0)
    mask = np.ones((1, 1), bool)

    def observe(depth, score):
        nonlocal attraction, exploration
        args = (attraction, exploration, [mask], [score], start,
                np.array([[depth]], np.float32), 90, start, orientation)
        attraction, exploration, _ = update(*args, *([0] if update is map_update_simple else []))

    observe(10.2, 0.8)
    before = attraction.copy()
    observe(10.3, 0.2)  # Same voxel, farther observation must not overwrite score.
    np.testing.assert_array_equal(attraction, before)
    observe(10.1, 0.6)
    assert np.any(attraction[..., 0] == np.float32(0.6))


def test_obstacle_rejects_invalid_depth():
    origin = airsim.Vector3r(0, 0, 0)
    result = obstacle_update(np.zeros((40, 40, 10)), origin,
                             np.array([[np.nan, np.inf, -1, 0, 250]]), 90,
                             origin, airsim.to_quaternion(0, 0, 0))
    assert not result.any()


def test_policy_observation_at_map_boundary():
    result = map_input_preparation(np.zeros((40, 40, 10, 2)), np.zeros((40, 40, 10)),
                                   np.zeros((40, 40, 10)), {"position": [0, 0, 0], "orientation": 1})
    assert result["attraction_map_input"].shape == (10, 20, 20)
    assert result["exploration_map_input"].shape == (10, 20, 20)
    assert result["obstacle_map_input"].shape == (4, 8, 8)
    assert np.any(result["obstacle_map_input"] == 1)


def test_qwen_contract():
    assert parse_object_scores("boat, lake;0.9,0.4") == (["boat", "lake"], [0.9, 0.4])
    for value in ["boat;nan", "boat;1.1", "boat,lake;0.5", "boat;0", "unformatted"]:
        with pytest.raises(ValueError):
            parse_object_scores(value)
