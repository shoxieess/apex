"""Versioned, source-attributed three-dimensional fleet memory in scene NED."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from uav_search.map_updating_numpy import trace_rays_vectorized
from uav_search.to_map_numpy import depth_image_to_world_points

SHAPE = (40, 40, 10)
CELL_M = 5.
RAY_RANGE_M = 50.


@dataclass
class LocalMemory:
    explored: np.ndarray
    occupied_at: np.ndarray
    attraction: np.ndarray
    semantic_depth: np.ndarray
    semantic_at: np.ndarray
    cleared_at: np.ndarray
    clear_streak: np.ndarray
    depth_sequence: int = 0
    semantic_sequence: int = 0
    geometry_at: float | None = None
    semantics_at: float | None = None


@dataclass(frozen=True)
class Snapshot:
    version: int
    explored: np.ndarray
    occupied: np.ndarray
    known_free: np.ndarray
    attraction: np.ndarray
    sources: dict
    peer_only_voxels: int


class FleetMemory:
    def __init__(self, task, obstacle_ttl=120., semantic_ttl=150.):
        self.task_key = task.key
        self.origin = np.array(task.map_origin_ned)
        self.obstacle_ttl = obstacle_ttl
        self.semantic_ttl = semantic_ttl
        self.version = 0
        self.offline_receivers = {}
        self.frozen_publishers = {}
        self.local = {
            uav.uav_id: LocalMemory(np.zeros(SHAPE, dtype=bool), np.full(SHAPE, -np.inf),
                                    np.zeros(SHAPE, np.float32), np.full(SHAPE, np.inf, dtype=np.float32),
                                    np.full(SHAPE, -np.inf), np.full(SHAPE, -np.inf),
                                    np.zeros(SHAPE, dtype=np.uint8))
            for uav in task.aircraft
        }

    def revise(self, task_key):
        self.task_key = task_key
        banks = [self.local, self.frozen_publishers, *self.offline_receivers.values()]
        for sources in banks:
            for bank in sources.values():
                bank.attraction.fill(0.)
                bank.semantic_depth.fill(np.inf)
                bank.semantic_at.fill(-np.inf)
                bank.semantic_sequence = 0
                bank.semantics_at = None
        self.version += 1

    def set_sharing(self, uav_id, online):
        if online == (uav_id not in self.offline_receivers):
            return False
        if online:
            del self.offline_receivers[uav_id]
            del self.frozen_publishers[uav_id]
        else:
            self.offline_receivers[uav_id] = deepcopy(self.local | self.frozen_publishers)
            self.frozen_publishers[uav_id] = deepcopy(self.local[uav_id])
        self.version += 1
        return True

    def grid(self, points):
        return np.floor((np.asarray(points) - self.origin) / CELL_M).astype(int)

    def bounded(self, voxels):
        return np.all((voxels >= 0) & (voxels < SHAPE), axis=-1)

    def update_geometry(self, task_key, observation):
        local = self.local.get(observation.uav_id)
        if task_key != self.task_key or local is None or observation.sequence <= local.depth_sequence:
            return False
        if local.geometry_at is not None and observation.captured_at <= local.geometry_at:
            return False
        updated = False
        clear_cells = np.zeros(SHAPE, dtype=bool)
        hit_cells = np.zeros(SHAPE, dtype=bool)
        for view in (observation.target, observation.forward):
            depth = view.depth
            valid = np.isfinite(depth) & (depth > 0)
            sample = np.zeros_like(valid)
            sample[2::5, 2::5] = True
            sample &= valid
            if not sample.any():
                continue
            updated = True
            projected = depth_image_to_world_points(depth, view.fov, view.position, view.orientation)
            points = projected[sample.ravel()]
            start = view.position.to_numpy_array().astype(float)
            rays = points - start
            distances = np.linalg.norm(rays, axis=1)
            factor = np.divide(RAY_RANGE_M, distances, out=np.ones_like(distances), where=distances > 0)
            ends = start + rays * np.minimum(1., factor[:, None])
            explored = trace_rays_vectorized(start, ends, self.origin, np.full(3, CELL_M), SHAPE)
            local.explored[tuple(explored.T)] = True
            # Stop clear-space evidence short of the measured surface by a cell diagonal.
            clear_range = np.minimum(RAY_RANGE_M, np.maximum(0., distances - CELL_M * np.sqrt(3.)))
            clear_fraction = np.divide(clear_range, distances, out=np.zeros_like(distances), where=distances > 0)
            clear_ends = start + rays * clear_fraction[:, None]
            free = trace_rays_vectorized(start, clear_ends, self.origin, np.full(3, CELL_M), SHAPE)
            clear_cells[tuple(free.T)] = True
            hits = self.grid(points[distances < RAY_RANGE_M])
            hits = hits[self.bounded(hits)]
            hit_cells[tuple(hits.T)] = True
        if not updated:
            return False
        clear_cells &= ~hit_cells
        local.clear_streak[~clear_cells] = 0
        local.clear_streak[clear_cells] = np.minimum(local.clear_streak[clear_cells] + 1, 2)
        local.cleared_at[local.clear_streak == 2] = observation.captured_at
        local.occupied_at[hit_cells] = observation.captured_at
        local.depth_sequence = observation.sequence
        local.geometry_at = observation.captured_at
        self.version += 1
        return True

    def update_semantics(self, task_key, observation, masks, scores):
        local = self.local.get(observation.uav_id)
        if task_key != self.task_key or local is None or observation.sequence <= local.semantic_sequence:
            return False
        if local.semantics_at is not None and observation.captured_at <= local.semantics_at:
            return False
        view = observation.target
        depth = view.depth
        valid = np.isfinite(depth) & (depth > 0) & (depth < RAY_RANGE_M)
        projected = depth_image_to_world_points(depth, view.fov, view.position, view.orientation)
        for mask, score in zip(masks, scores):
            if mask is None or not np.isfinite(score) or not 0 <= score <= 1:
                continue
            pixels = np.asarray(mask, dtype=bool) & valid
            points = self.grid(projected[pixels.ravel()])
            inside = self.bounded(points)
            if not inside.any():
                continue
            indices = np.ravel_multi_index(points[inside].T, SHAPE)
            closest = np.full(np.prod(SHAPE), np.inf, dtype=np.float32)
            np.minimum.at(closest, indices, depth[pixels][inside])
            closest = closest.reshape(SHAPE)
            stale = observation.captured_at - local.semantic_at > self.semantic_ttl
            better = np.isfinite(closest) & ((closest < local.semantic_depth) | stale)
            local.semantic_depth[better] = closest[better]
            local.attraction[better] = score
            local.semantic_at[better] = observation.captured_at
        local.semantic_sequence = observation.sequence
        local.semantics_at = observation.captured_at
        self.version += 1
        return True

    def snapshot(self, uav_id, now, *, include_peers=True):
        if not include_peers:
            sources = {uav_id: self.local[uav_id]}
        elif uav_id in self.offline_receivers:
            sources = self.offline_receivers[uav_id] | {uav_id: self.local[uav_id]}
        else:
            sources = self.local | self.frozen_publishers
        banks = list(sources.values())
        explored = np.logical_or.reduce([bank.explored for bank in banks])
        occupied = np.logical_or.reduce([(now - bank.occupied_at <= self.obstacle_ttl)
                                         & (bank.occupied_at >= bank.cleared_at) for bank in banks])
        newest_hit = np.maximum.reduce([bank.occupied_at for bank in banks])
        newest_clear = np.maximum.reduce([bank.cleared_at for bank in banks])
        known_free = (~occupied & (newest_clear > newest_hit) & (now - newest_clear <= self.obstacle_ttl))
        depths = np.stack([np.where(now - bank.semantic_at <= self.semantic_ttl, bank.semantic_depth, np.inf)
                           for bank in banks])
        selected = np.argmin(depths, axis=0)[None, ...]
        scores = np.stack([bank.attraction for bank in banks])
        closest = np.min(depths, axis=0)
        attraction = np.stack((np.where(np.isfinite(closest), np.take_along_axis(scores, selected, axis=0)[0], 0.),
                               closest), axis=-1)
        return Snapshot(self.version, explored, occupied, known_free, attraction,
                        {key: {'depth': bank.depth_sequence, 'semantic': bank.semantic_sequence,
                               'geometry_age_s': None if bank.geometry_at is None else max(0., now - bank.geometry_at),
                               'semantic_age_s': None if bank.semantics_at is None else max(0., now - bank.semantics_at)}
                         for key, bank in sources.items()},
                        0 if uav_id is None else int(np.count_nonzero(explored & ~self.local[uav_id].explored)))

    def score(self, snapshot, endpoint, beyond):
        cells = self.grid(np.linspace(endpoint, beyond, 4))
        cells = np.unique(cells[self.bounded(cells)], axis=0)
        if not len(cells):
            return -1.
        cells = tuple(cells.T)
        return float((~snapshot.explored[cells]).mean() - snapshot.occupied[cells].mean())
