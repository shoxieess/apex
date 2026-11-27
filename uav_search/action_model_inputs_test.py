import numpy as np

from uav_search.to_map_test import to_map_xyz

def obstacle_update(obstacle_map, start_position, depth_image, camera_fov, camera_position, camera_orientation):
    from uav_search.to_map_numpy import depth_image_to_world_points
    new_map = obstacle_map.copy()
    origin = start_position.to_numpy_array() - np.array([100, 100, 25])
    points = depth_image_to_world_points(depth_image, camera_fov, camera_position, camera_orientation)
    valid = np.isfinite(depth_image) & (depth_image > 0) & (depth_image < 250)
    indices = np.floor((points[valid.ravel()] - origin) / 5).astype(int)
    indices = indices[np.all((indices >= 0) & (indices < new_map.shape), axis=1)]
    if len(indices):
        new_map[tuple(indices.T)] = 1
    return new_map

def _crop_rotate_and_pad(full_map: np.ndarray, center_coords: np.ndarray, crop_size: tuple, padding_value: float, orientation: int) -> np.ndarray:
    local_map = np.full(crop_size, padding_value, dtype=full_map.dtype)
    center_indices = np.round(center_coords).astype(int)

    map_dims = full_map.shape
    half_size = np.array(crop_size) // 2

    src_start = center_indices - half_size
    src_end = center_indices + half_size

    dest_start = np.zeros_like(half_size)
    dest_end = np.array(crop_size, dtype=int)

    for i in range(3):
        if src_start[i] < 0:
            dest_start[i] = -src_start[i]
            src_start[i] = 0

        if src_end[i] > map_dims[i]:
            dest_end[i] -= (src_end[i] - map_dims[i])
            src_end[i] = map_dims[i] 

    src_slice = tuple(slice(s, e) for s, e in zip(src_start, src_end))
    dest_slice = tuple(slice(s, e) for s, e in zip(dest_start, dest_end))

    if all(s.start < s.stop for s in src_slice):
        local_map[dest_slice] = full_map[src_slice]

    rotated_map = np.rot90(local_map, k=orientation, axes=(0, 1))
    return rotated_map

def map_input_preparation(attraction_map, exploration_map, obstacle_map, uav_pose: dict):
    position = np.array(uav_pose['position'])
    orientation = uav_pose['orientation']

    attraction_map_input = _crop_rotate_and_pad(
        full_map=attraction_map[:, :, :, 0],
        center_coords=position,
        crop_size=(20, 20, 10),
        padding_value=-1.0,
        orientation=orientation
    )

    exploration_map_input = _crop_rotate_and_pad(
        full_map=exploration_map,
        center_coords=position,
        crop_size=(20, 20, 10),
        padding_value=-1.0,
        orientation=orientation
    )

    obstacle_map_input = _crop_rotate_and_pad(
        full_map=obstacle_map,
        center_coords=position,
        crop_size=(8, 8, 4),
        padding_value=1.0,
        orientation=orientation
    )
    
    map_input = {
        'attraction_map_input': np.transpose(attraction_map_input,(2,0,1)),
        'exploration_map_input': np.transpose(exploration_map_input,(2,0,1)),
        'obstacle_map_input': np.transpose(obstacle_map_input,(2,0,1))
    }
    
    return map_input

def map_input_preparation_z(attraction_map, exploration_map, obstacle_map, uav_pose: dict):
    position = np.array(uav_pose['position'])
    orientation = uav_pose['orientation']

    attraction_map_input = _crop_rotate_and_pad(
        full_map=attraction_map[:, :, :, 0],
        center_coords=position,
        crop_size=(40, 40, 10),
        padding_value=-1.0,
        orientation=orientation
    )

    exploration_map_input = _crop_rotate_and_pad(
        full_map=exploration_map,
        center_coords=position,
        crop_size=(40, 40, 10),
        padding_value=-1.0,
        orientation=orientation
    )

    obstacle_map_input = _crop_rotate_and_pad(
        full_map=obstacle_map,
        center_coords=position,
        crop_size=(40, 40, 10),
        padding_value=1.0,
        orientation=orientation
    )
    
    map_input = {
        'attraction_map_input': attraction_map_input,
        'exploration_map_input': exploration_map_input,
        'obstacle_map_input': obstacle_map_input
    }
    
    return map_input