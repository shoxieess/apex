"""AirSim fleet pilot for partitioned search and independent cross-vehicle review."""

import asyncio
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
import json
import math
from pathlib import Path
import time

import numpy as np

from uav_search.fleet_airsim import FleetAirSim, ObservationSyncError, VehicleContact, heading_error
from uav_search.fleet_contracts import FleetPorts, load_fleet_assignment
from uav_search.fleet_memory import FleetMemory
from uav_search.policy_runtime import Policy, policy_inputs


@dataclass(frozen=True)
class SearchOptions:
    camera_pitch_deg: float = -30.
    step_m: float = 4.
    candidate_max_age_s: float = 75.
    candidate_match_m: float = 6.
    review_baseline_m: float = 8.
    min_visual_confidence: float = .75
    semantic_period_s: float = 12.
    semantic_delay_s: float = 0.
    semantic_max_age_s: float = 150.
    detector_box_threshold: float = .25
    detector_text_threshold: float = .23

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in asdict(self).values())
                or not -75 <= self.camera_pitch_deg <= 0 or not 1 <= self.step_m <= 5
                or not 0 <= self.semantic_delay_s <= 60 or self.semantic_period_s <= 0
                or self.semantic_max_age_s <= 0
                or min(self.candidate_max_age_s, self.candidate_match_m, self.review_baseline_m) <= 0
                or not all(0 < v <= 1 for v in (self.min_visual_confidence, self.detector_box_threshold,
                                               self.detector_text_threshold))):
            raise ValueError('Invalid fleet search settings')


def load_profile(path, fleet_size=None):
    values = json.loads(Path(path).read_text())
    return load_fleet_assignment(values, fleet_size), SearchOptions(**values.get('search', {}))


class Inference:
    def __init__(self, detector_device, semantic_device):
        import torch

        torch.set_num_threads(2)
        self.detector_device = detector_device
        self.semantic_device = semantic_device
        self.target_models = None
        self.semantic_models = None

    @staticmethod
    def dino(device):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from uav_search.config import DINO_MODEL_DIR

        return (AutoProcessor.from_pretrained(DINO_MODEL_DIR, local_files_only=True),
                AutoModelForZeroShotObjectDetection.from_pretrained(
                    DINO_MODEL_DIR, local_files_only=True).to(device).eval())

    def detect(self, frame, task, options):
        from uav_search.detection_test import detection_test

        if self.target_models is None:
            self.target_models = self.dino(self.detector_device)
        view = frame.target
        return detection_test(*self.target_models, frame.rgb, view.depth, view.fov, view.position,
                              view.orientation, task.detector_labels[0], return_details=True,
                              box_threshold=options.detector_box_threshold, text_threshold=options.detector_text_threshold,
                              max_candidates=3, prompt_labels=list(task.detector_labels))

    @staticmethod
    def describe(frame, task):
        from uav_search.api_test import generate_object_description

        image = frame.rgb.copy()
        image.thumbnail((512, 512))
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        encoded = base64.b64encode(buffer.getvalue()).decode()
        return generate_object_description(encoded, task.description, max_attempts=2, timeout_s=30)

    def semantics(self, frame, task, response):
        from transformers import SamModel, SamProcessor
        from uav_search.config import SAM_MODEL_DIR
        from uav_search.grounded_sam_test import grounded_sam
        from uav_search.map_updating_numpy import add_masks, downsample_masks

        if self.semantic_models is None:
            self.semantic_models = (*self.dino(self.semantic_device),
                                    SamProcessor.from_pretrained(SAM_MODEL_DIR, local_files_only=True),
                                    SamModel.from_pretrained(SAM_MODEL_DIR, local_files_only=True)
                                    .to(self.semantic_device).eval())
        result, scores = grounded_sam(None, None, *self.semantic_models, frame.rgb, None, task.description,
                                      scene_response=response)
        if not result['success']:
            raise RuntimeError(result.get('error') or 'semantic response unavailable')
        return downsample_masks(add_masks(result['masks']), target_shape=frame.target.depth.shape), scores


@dataclass
class Review:
    owner: str
    opening: dict
    expires_at: float
    command_id: str | None = None

    @property
    def review_id(self):
        return (self.opening['observation_id'] if self.command_id is None
                else f"{self.opening['observation_id']}:{self.command_id}")

    def point(self):
        return np.array(self.opening['point_ned'])


@dataclass(frozen=True)
class Approach:
    owner: str
    point: np.ndarray
    goal: np.ndarray
    expires_at: float
    review_id: str


def approach_goal(aircraft, position, target, altitude, threshold):
    north_min, east_min, north_max, east_max = aircraft.region_xy
    low = np.array([north_min, east_min]) + 2.
    high = np.array([north_max, east_max]) - 2.
    nearest = np.clip(target[:2], low, high)
    if np.linalg.norm(nearest - target[:2]) >= 2.:
        # The partition already provides stand-off. Preserve the closest in-bounds point.
        goal = np.r_[nearest, altitude]
    else:
        delta = position[:2] - target[:2]
        length = np.linalg.norm(delta)
        if length < .1:
            return None
        goal = np.r_[np.clip(target[:2] + delta * (3. / length), low, high), altitude]
    if (np.linalg.norm(goal - target) >= threshold - .4 or np.linalg.norm(goal[:2] - target[:2]) < 2.):
        return None
    return goal


def independent_match(opening, frame, point, options, *, allow_same_uav=False):
    return ((allow_same_uav or opening['uav_id'] != frame.uav_id) and opening['observation_id'] != frame.key
            and np.linalg.norm(np.asarray(opening['point_ned']) - point) <= options.candidate_match_m
            and np.linalg.norm(np.asarray(opening['camera_ned']) - frame.target.position.to_numpy_array())
            >= options.review_baseline_m)


def save_visual_evidence(output, directory, frame, proposal, verified):
    directory.mkdir(parents=True, exist_ok=True)
    evidence_path = directory / f'{frame.key}.png'
    evidence_path.write_bytes(frame.png)
    depth_path = directory / f'{frame.key}-depth.npy'
    np.save(depth_path, frame.target.depth, allow_pickle=False)
    camera = frame.target.orientation
    return dict(observation_id=frame.key, uav_id=frame.uav_id, capture_ns=frame.sim_time_ns,
                captured_monotonic=frame.captured_at, camera_ned=frame.target.position.to_numpy_array().tolist(),
                camera_quaternion_xyzw=[camera.x_val, camera.y_val, camera.z_val, camera.w_val],
                camera_fov_deg=frame.target.fov, camera_id='0', rgb_size=list(frame.rgb.size),
                point_ned=proposal['point'], detector_box=proposal['box'],
                detector_confidence=proposal['confidence'], detector_phrase=proposal['detector_phrase'],
                verification=verified, rgb=str(evidence_path.relative_to(output)), depth=str(depth_path.relative_to(output)))


def bearing(start, end):
    delta = end - start
    return math.degrees(math.atan2(delta[1], delta[0]))


def endpoint_at(position, heading, distance, altitude):
    angle = math.radians(heading)
    return np.array([position[0] + distance * math.cos(angle), position[1] + distance * math.sin(angle), altitude])


class FleetSearch:
    def __init__(self, task, options, output, ports, detector_device='cpu', semantic_device='cpu', *,
                 semantic_mapping=True, fleet_policy=None):
        self.task, self.options, self.output, self.ports = task, options, output, ports
        self.semantic_mapping = semantic_mapping
        self.memory = FleetMemory(task, semantic_ttl=options.semantic_max_age_s)
        self.inference = Inference(detector_device, semantic_device)
        self.fleet_policy = fleet_policy
        self.policy = Policy() if fleet_policy is None else None
        self.detection_pool = ThreadPoolExecutor(1, thread_name_prefix='fleet-dino')
        self.semantic_pool = ThreadPoolExecutor(1, thread_name_prefix='fleet-semantic')
        self.platform = FleetAirSim(task, options.camera_pitch_deg)
        self.vehicles = self.platform.vehicles
        self.monitor_pool = ThreadPoolExecutor(1, thread_name_prefix='fleet-telemetry')
        self.detectors = {}
        self.semantic_jobs = {}
        self.next_semantic = dict.fromkeys(self.vehicles, 0.)
        self.faults = {}
        self.airborne = set()
        self.exhausted = set()
        self.moves = dict.fromkeys(self.vehicles, 0)
        self.frames = dict.fromkeys(self.vehicles, 0)
        self.last_review_frame = {}
        self.review = None
        self.confirmation = None
        self.approach = None
        self.approach_result = None
        self.positions = {}
        self.active = set(self.vehicles)
        self.assignments = [task]
        self.revision_holds = {}
        self.pause_holds = set()
        self.budget_done = False
        self.started_at = math.inf
        self.deadline = math.inf
        self.monitor_done = False
        self.minimum_distance = math.inf
        self.collisions = set()
        self.safety_breach = False

    async def rpc(self, name, method, *args):
        return await self.platform.call(name, method, *args)

    def expired(self):
        return (time.monotonic() >= self.deadline
                or self.task.expires_at is not None and time.time() >= self.task.expires_at)

    def stopped(self):
        if (self.ports.cancelled or self.collisions or self.safety_breach or self.expired()
                or self.active <= self.faults.keys()):
            return True
        if self.ports.pending_revision:
            return False
        completed_confirmation = self.confirmation is not None and self.task.completion_mode == 'confirm'
        return completed_confirmation or self.approach_result is not None or self.budget_done

    def dispatch_blocked(self, name):
        return (self.stopped() or self.ports.is_paused(name) or self.ports.pending_revision is not None
                or self.ports.review_request is not None or name not in self.active or name in self.faults)

    def set_sharing(self, name, online, reason):
        if online and name in self.faults:
            return
        if self.memory.set_sharing(name, online):
            self.ports.emit('map_sharing_changed', uav_id=name, online=online, reason=reason,
                            map_version=self.memory.version)

    def fault(self, name, reason):
        if name not in self.faults:
            self.faults[name] = reason
            self.set_sharing(name, False, reason)
            self.ports.emit('execution_anomaly', uav_id=name, reason=reason)
            self.ports.emit('replan_request', uav_id=name, reason=reason,
                            remaining_s=max(0., self.deadline - time.monotonic()), map_version=self.memory.version)
        if self.review and self.review.owner == name:
            failed_review = self.review
            self.ports.emit('review_released', review_id=failed_review.review_id, reason='reviewer_unavailable')
            self.last_review_frame.pop(failed_review.review_id, None)
            self.review = None
            source = failed_review.opening['uav_id']
            if source in self.active and source not in self.faults and time.monotonic() < failed_review.expires_at:
                self.assign_review(source, failed_review.opening, f'failover-{name}')
        if self.approach and self.approach.owner == name:
            self.finish_approach('approach_vehicle_unavailable')

    async def hold_for_revision(self, name, vehicle, pending):
        command_id, revised = pending
        if self.revision_holds.get(name, (None,))[0] != command_id:
            await self.rpc(name, vehicle.hover)
            position, _ = await self.rpc(name, vehicle.state)
            self.revision_holds[name] = command_id, position
            self.ports.emit('revision_hold', uav_id=name, command_id=command_id, position_ned=position.tolist())
        if self.ports.pending_revision is not pending or self.stopped():
            return
        available = self.vehicles.keys() - self.faults.keys()
        if any(self.revision_holds.get(other, (None,))[0] != command_id for other in available):
            return
        reason = self.validate_revision(revised)
        if reason:
            self.ports.resolve_revision(False, reason)
            self.revision_holds.clear()
            return
        self.task = revised
        self.assignments.append(revised)
        self.active = {uav.uav_id for uav in revised.aircraft}
        for uav in revised.aircraft:
            self.vehicles[uav.uav_id].aircraft = uav
        self.deadline = self.started_at + revised.timeout_s
        self.memory.revise(revised.key)
        self.next_semantic = dict.fromkeys(self.vehicles, 0.)
        self.exhausted.clear()
        self.budget_done = False
        self.review = self.approach = self.confirmation = self.approach_result = None
        self.last_review_frame.clear()
        self.revision_holds.clear()
        self.ports.resolve_revision(True, 'vehicles_held_and_constraints_valid')
        self.ports.progress('paused' if self.ports.paused else 'searching', uav_ids=sorted(self.active))

    def validate_revision(self, revised):
        if (time.monotonic() >= self.started_at + revised.timeout_s
                or revised.expires_at is not None and time.time() >= revised.expires_at):
            return 'revision_expired_at_handoff'
        selected = {uav.uav_id for uav in revised.aircraft}
        if selected & self.faults.keys():
            return 'vehicle_unavailable'
        reserved = [vehicle.aircraft for name, vehicle in self.vehicles.items() if name not in selected]
        for uav in revised.aircraft:
            if not uav.contains(self.revision_holds[uav.uav_id][1], margin=.75):
                return 'vehicle_outside_revised_partition'
            if any(uav.separation(region) < revised.min_separation_m for region in reserved):
                return 'conflict_with_parked_vehicle_partition'
        return None

    def apply_review_request(self):
        request = self.ports.review_request
        self.ports.review_request = None
        opening = (self.review.opening if self.review else
                   self.confirmation['evidence'][0] if self.confirmation else None)
        reason = None
        if request.task_key != self.task.key or time.time() >= request.expires_at:
            reason = 'expired_or_superseded'
        elif not opening or request.observation_id not in (None, opening['observation_id']):
            reason = 'candidate_unavailable'
        elif time.monotonic() - opening['captured_monotonic'] >= self.options.candidate_max_age_s:
            reason = 'candidate_expired'
        else:
            peers = sorted(self.active - self.faults.keys() - {opening['uav_id']})
            owner = request.uav_id or (peers[0] if peers else None)
            if owner not in peers:
                reason = 'independent_reviewer_unavailable'
        if reason:
            self.ports.emit('review_request_rejected', command_id=request.command_id, reason=reason)
            return
        if self.review:
            self.last_review_frame.pop(self.review.review_id, None)
        self.review = None
        self.approach = self.confirmation = self.approach_result = None
        self.assign_review(owner, opening, request.command_id)
        self.ports.emit('review_request_effective', command_id=request.command_id, review_id=self.review.review_id)

    async def capture(self, name):
        self.frames[name] += 1
        try:
            frame = await self.platform.capture(name, self.frames[name])
        except ObservationSyncError as error:
            self.ports.emit('capture_retry', uav_id=name, reason=str(error))
            await self.rpc(name, self.vehicles[name].hover)
            self.frames[name] += 1
            frame = await self.platform.capture(name, self.frames[name])
        if name in self.faults or name not in self.active:
            return frame
        if self.memory.update_geometry(self.task.key, frame):
            self.ports.emit('map_commit', uav_id=name, observation_id=frame.key, layer='geometry',
                            map_version=self.memory.version, capture_ns=frame.sim_time_ns)
        now = time.monotonic()
        job = self.semantic_jobs.get(name)
        if self.semantic_mapping and now >= self.next_semantic[name] and (job is None or job.done()) and not self.stopped():
            self.next_semantic[name] = now + self.options.semantic_period_s
            self.semantic_jobs[name] = asyncio.create_task(self.semantic_update(frame, self.task))
        return frame

    async def semantic_update(self, frame, task):
        loop = asyncio.get_running_loop()
        try:
            self.ports.emit('semantic_started', uav_id=frame.uav_id, observation_id=frame.key)
            if self.options.semantic_delay_s and frame.sequence == 1:
                await asyncio.sleep(self.options.semantic_delay_s)
            response = await asyncio.to_thread(self.inference.describe, frame, task)
            if not response['success']:
                raise RuntimeError(response.get('response') or 'semantic response unavailable')
            if self.ports.cancelled:
                return
            masks, scores = await loop.run_in_executor(self.semantic_pool, self.inference.semantics, frame,
                                                       task, response)
            if (task is not self.task or frame.uav_id in self.faults or self.ports.cancelled
                    or time.monotonic() - frame.captured_at > self.options.semantic_max_age_s):
                self.ports.emit('semantic_discarded', uav_id=frame.uav_id, observation_id=frame.key,
                                source_task_key=task.key)
                return
            if self.memory.update_semantics(task.key, frame, masks, scores):
                self.ports.emit('map_commit', uav_id=frame.uav_id, observation_id=frame.key, layer='attraction',
                                map_version=self.memory.version, nonzero_voxels=int(np.count_nonzero(
                                    self.memory.local[frame.uav_id].attraction)))
        except Exception as error:
            self.ports.emit('semantic_unavailable', uav_id=frame.uav_id, reason=str(error))

    def observe(self, frame, review=None):
        name = frame.uav_id
        current = self.detectors.get(name)
        if current is None or current.done():
            previews = self.output / 'observations'
            previews.mkdir(exist_ok=True)
            filename = f'{frame.key}.png' if review else f'latest-{name}.png'
            (previews / filename).write_bytes(frame.png)
            self.detectors[name] = asyncio.create_task(self.detect_and_verify(frame, review, self.task))
            return True
        return False

    async def detect_and_verify(self, frame, review, task):
        from uav_search.mission import verify_candidate

        loop = asyncio.get_running_loop()
        try:
            proposals = await loop.run_in_executor(self.detection_pool, self.inference.detect, frame,
                                                   task, self.options)
            if task is not self.task:
                self.ports.emit('detection_discarded', observation_id=frame.key, source_task_key=task.key)
                return
            self.ports.emit('detection_completed', uav_id=frame.uav_id, observation_id=frame.key,
                            proposals=[dict(point_ned=p['point'], box=p['box'], confidence=p['confidence']) for p in proposals],
                            review_id=review.review_id if review else None)
            for proposal in proposals:
                if self.dispatch_blocked(frame.uav_id) or self.confirmation:
                    return
                point = np.array(proposal['point'])
                if not np.isfinite(point).all() or not self.memory.bounded(self.memory.grid(point)):
                    continue
                if review and (review is not self.review or time.monotonic() >= review.expires_at
                               or not independent_match(review.opening, frame, point, self.options,
                                                        allow_same_uav=review.owner == review.opening['uav_id'])):
                    continue
                if not review and self.review:
                    return
                age = time.monotonic() - frame.captured_at
                if age >= self.options.candidate_max_age_s:
                    return
                verified = await asyncio.to_thread(verify_candidate, frame.rgb, proposal['box'], task.description)
                if task is not self.task:
                    self.ports.emit('detection_discarded', observation_id=frame.key, source_task_key=task.key)
                    return
                self.ports.emit('appearance_result', uav_id=frame.uav_id, observation_id=frame.key,
                                review_id=review.review_id if review else None, match=verified['match'],
                                confidence=verified['confidence'], reason=verified['reason'])
                if (verified['match'] and verified['confidence'] >= self.options.min_visual_confidence
                        and time.monotonic() - frame.captured_at < self.options.candidate_max_age_s
                        and not self.dispatch_blocked(frame.uav_id)):
                    if self.accept_evidence(frame, proposal, verified, review):
                        return
        except Exception as error:
            self.ports.emit('detection_unavailable', uav_id=frame.uav_id, reason=str(error))

    def accept_evidence(self, frame, proposal, verified, review):
        now = time.monotonic()
        if self.confirmation or review is not self.review or review and now >= review.expires_at:
            return False
        peers = sorted(self.active - self.faults.keys() - {frame.uav_id})
        evidence = save_visual_evidence(self.output, self.output / 'evidence', frame, proposal, verified)
        if review:
            first = review.opening
            self.confirmation = dict(estimate_ned=np.mean([first['point_ned'], evidence['point_ned']], axis=0).tolist(),
                                     estimate_spread_m=float(np.linalg.norm(np.asarray(first['point_ned']) - evidence['point_ned'])),
                                     evidence=[first, evidence], review_id=review.review_id)
            self.ports.emit('cross_uav_confirmed' if first['uav_id'] != frame.uav_id else 'same_uav_confirmed',
                            review_id=review.review_id,
                            observation_ids=[first['observation_id'], evidence['observation_id']],
                            uav_ids=[first['uav_id'], frame.uav_id], estimate_ned=self.confirmation['estimate_ned'])
            self.review = None
            if self.task.completion_mode == 'approach':
                self.assign_approach()
        else:
            self.assign_review(peers[0] if peers else frame.uav_id, evidence)
        return True

    def assign_review(self, owner, evidence, command_id=None):
        expiry = evidence['captured_monotonic'] + self.options.candidate_max_age_s
        self.review = Review(owner, evidence, expiry, command_id)
        self.ports.progress('reviewing', review_id=self.review.review_id)
        self.ports.emit('review_assigned', review_id=self.review.review_id, uav_id=owner,
                        source_uav_id=evidence['uav_id'], source_observation_id=evidence['observation_id'],
                        point_ned=evidence['point_ned'], rgb=evidence['rgb'])

    def assign_approach(self):
        point = np.asarray(self.confirmation['estimate_ned'])
        candidates = []
        for name, position in self.positions.items():
            if name not in self.active or name in self.faults or name in self.exhausted:
                continue
            goal = approach_goal(self.vehicles[name].aircraft, position, point, position[2],
                                 self.task.approach_distance_m)
            if goal is not None:
                candidates.append((float(np.linalg.norm(position - goal)), name, goal))
        if not candidates:
            self.finish_approach('no_waypoint_in_partition')
            return
        _, owner, goal = min(candidates)
        expiry = min(view['captured_monotonic'] for view in self.confirmation['evidence']) + self.options.candidate_max_age_s
        self.approach = Approach(owner, point, goal, expiry, self.confirmation['review_id'])
        self.ports.progress('approaching', uav_id=owner, review_id=self.approach.review_id)
        self.ports.emit('approach_assigned', uav_id=owner, review_id=self.approach.review_id, goal_ned=goal.tolist(),
                        target_ned=point.tolist(), expires_monotonic=expiry)

    def finish_approach(self, reason, position=None):
        approach = self.approach
        self.approach_result = dict(success=reason == 'observation_distance_reached', reason=reason,
                                    uav_id=approach.owner if approach else None,
                                    final_ned=position.tolist() if position is not None else None,
                                    estimate_distance_m=float(np.linalg.norm(position - approach.point))
                                    if position is not None and approach else None)
        self.approach = None
        self.ports.emit('approach_finished', **self.approach_result)

    async def approach_step(self, name, vehicle, frame, approach):
        if time.monotonic() >= approach.expires_at:
            self.finish_approach('target_evidence_expired', frame.position)
            return frame
        heading = bearing(frame.position, approach.goal)
        await self.rpc(name, vehicle.face, heading)
        frame = await self.capture(name)
        if self.dispatch_blocked(name) or approach is not self.approach:
            return frame
        if time.monotonic() >= approach.expires_at:
            self.finish_approach('target_evidence_expired', frame.position)
            return frame
        if np.linalg.norm(frame.position - approach.point) <= self.task.approach_distance_m:
            self.finish_approach('observation_distance_reached', frame.position)
            return frame
        delta = approach.goal[:2] - frame.position[:2]
        remaining = np.linalg.norm(delta)
        if remaining < .35 or abs(heading_error(frame.yaw_deg, heading)) > 8:
            self.finish_approach('approach_alignment_unavailable', frame.position)
            return frame
        step = min(remaining, self.options.step_m)
        # Hold cruise height during long steps, and keep short translations level
        # when the correction would take them outside the forward depth corridor.
        altitude = frame.position[2]
        if abs(altitude - self.task.cruise_z) <= .15 * step:
            altitude = self.task.cruise_z
        endpoint = np.r_[frame.position[:2] + delta / remaining * step, altitude]
        end, reason = await self.rpc(name, vehicle.move, frame, endpoint)
        self.ports.emit('approach_movement', uav_id=name, review_id=approach.review_id,
                        before_ned=frame.position.tolist(), intended_ned=endpoint.tolist(), after_ned=end.tolist(),
                        blocked=reason, observation_id=frame.key)
        if approach is not self.approach or self.ports.pending_revision or self.ports.review_request:
            return frame
        if reason:
            self.finish_approach(reason, end)
        elif np.linalg.norm(end - approach.point) <= self.task.approach_distance_m:
            self.finish_approach('observation_distance_reached', end)
        else:
            return await self.capture(name)
        return frame

    def search_heading(self, frame, snapshot, local_snapshot, vehicle, previous, blocked, probabilities):
        scores = []
        affected = 0
        for action, turn in enumerate((0., -90., 90., 180.)):
            heading = frame.yaw_deg + turn
            endpoint = endpoint_at(frame.position, heading, self.options.step_m, self.task.cruise_z)
            if not vehicle.aircraft.contains(endpoint, margin=1.5):
                continue
            view_ahead = endpoint_at(frame.position, heading, self.options.step_m + 12, self.task.cruise_z)
            novelty = self.memory.score(snapshot, endpoint, view_ahead)
            affected += int(novelty != self.memory.score(local_snapshot, endpoint, view_ahead))
            repeat_cost = .6 if previous and np.linalg.norm(endpoint - previous[-1]) < 2. else 0.
            block_cost = 2. if any(np.linalg.norm(endpoint - point) < 1.5 for point in blocked) else 0.
            # Prefer the launch survey heading until the first translation.
            launch_bonus = .8 if not self.moves[frame.uav_id] and action == 0 else 0.
            scores.append((novelty + .35 * probabilities[action] + launch_bonus - repeat_cost - block_cost, heading))
        return (max(scores)[1] if scores else None), probabilities.tolist(), affected

    async def search(self, name, vehicle, frame, previous, blocked, *, task_attraction=None, policy_task=None):
        now = time.monotonic()
        snapshot = self.memory.snapshot(name, now)
        local = self.memory.snapshot(name, now, include_peers=False)
        inputs = policy_inputs(self.memory, snapshot, frame, task_attraction=task_attraction)
        worker_evidence = {}
        if self.fleet_policy is None:
            probabilities = self.policy.probabilities(inputs)
        else:
            probabilities, worker_evidence = await self.fleet_policy.probabilities(name, inputs)
            worker_evidence.pop('uav_id')
        heading, probabilities, peer_scores = self.search_heading(frame, snapshot, local, vehicle, previous, blocked,
                                                                 probabilities)
        self.ports.emit('search_decision', uav_id=name, map_version=snapshot.version, sources=snapshot.sources,
                        peer_only_voxels=snapshot.peer_only_voxels, peer_changed_action_scores=peer_scores,
                        heading_deg=heading, ppo=probabilities, policy_task=policy_task, **worker_evidence)
        if heading is None or self.dispatch_blocked(name):
            return frame
        await self.rpc(name, vehicle.face, heading)
        frame = await self.capture(name)
        if (self.dispatch_blocked(name)
                or abs(heading_error(frame.yaw_deg, heading)) > 8):
            return frame
        endpoint = endpoint_at(frame.position, frame.yaw_deg, self.options.step_m, self.task.cruise_z)
        end, reason = await self.rpc(name, vehicle.move, frame, endpoint)
        moved = float(np.linalg.norm(end[:2] - frame.position[:2]))
        if reason is None and moved >= .8:
            self.moves[name] += 1
            previous.append(frame.position)
            blocked.clear()
        elif reason is None:
            reason = 'insufficient_displacement'
        if reason:
            blocked.append(endpoint)
        self.ports.emit('movement', uav_id=name, before_ned=frame.position.tolist(), after_ned=end.tolist(),
                        intended_ned=endpoint.tolist(), actual_horizontal_m=moved, blocked=reason,
                        map_version=snapshot.version, observation_id=frame.key)
        if reason is not None:
            return frame
        if self.fleet_policy is not None:
            await self.rpc(name, vehicle.hover)
        return await self.capture(name)

    async def review_candidate(self, name, vehicle, frame, review):
        heading = bearing(frame.position, review.point())
        await self.rpc(name, vehicle.face, heading)
        if self.dispatch_blocked(name) or review is not self.review:
            return frame
        frame = await self.capture(name)
        if (not self.dispatch_blocked(name) and review is self.review
                and abs(heading_error(frame.yaw_deg, heading)) <= 8 and self.observe(frame, review)):
            attempts = self.last_review_frame.get(review.review_id, 0) + 1
            self.last_review_frame[review.review_id] = attempts
            self.ports.emit('review_observation', review_id=review.review_id, uav_id=name, observation_id=frame.key,
                            heading_deg=frame.yaw_deg, attempt=attempts)
        return frame

    async def move_for_review(self, name, vehicle, frame, review, blocked):
        north_min, east_min, north_max, east_max = vehicle.aircraft.region_xy
        origin = np.asarray(review.opening['camera_ned'])[:2]
        candidates = []
        for north in (north_min + 2, north_max - 2):
            for east in (east_min + 2, east_max - 2):
                point = np.array([north, east, self.task.cruise_z])
                available = np.linalg.norm(point[:2] - frame.position[:2])
                if available < 1. or np.linalg.norm(point[:2] - origin) < self.options.review_baseline_m + 1.:
                    continue
                heading = bearing(frame.position, point)
                endpoint = endpoint_at(frame.position, heading, min(self.options.step_m, available), self.task.cruise_z)
                if any(np.linalg.norm(endpoint - old) < 1.5 for old in blocked):
                    continue
                candidates.append((float(np.linalg.norm(endpoint[:2] - origin)), heading, endpoint))
        if not candidates:
            self.release_review('no_independent_viewpoint')
            return frame
        _, heading, endpoint = max(candidates, key=lambda choice: choice[0])
        await self.rpc(name, vehicle.face, heading)
        frame = await self.capture(name)
        if self.dispatch_blocked(name) or review is not self.review:
            return frame
        end, reason = await self.rpc(name, vehicle.move, frame, endpoint)
        if reason:
            blocked.append(endpoint)
        else:
            blocked.clear()
        self.ports.emit('review_reposition', review_id=review.review_id, uav_id=name,
                        before_ned=frame.position.tolist(), after_ned=end.tolist(), blocked=reason)
        return frame if reason else await self.capture(name)

    def release_review(self, reason):
        review = self.review
        self.review = None
        self.last_review_frame.pop(review.review_id, None)
        self.ports.progress('searching', reason=reason, review_id=review.review_id)

    async def fly(self, name, vehicle):
        previous, blocked = deque(maxlen=1), deque(maxlen=4)
        try:
            position = await self.rpc(name, vehicle.start)
            self.airborne.add(name)
            self.positions[name] = position
            self.ports.emit('vehicle_ready', uav_id=name, vehicle_name=vehicle.name, position_ned=position.tolist(),
                            initial_contact_ns=vehicle.initial_contact_ns)
            frame = await self.capture(name)
            steps = 0
            pause_reported = False
            last_task = self.task
            while not self.stopped() and name not in self.faults:
                if self.ports.pending_revision:
                    await self.hold_for_revision(name, vehicle, self.ports.pending_revision)
                    await asyncio.sleep(.1)
                    continue
                if last_task is not self.task:
                    last_task = self.task
                    previous.clear()
                    blocked.clear()
                    if name in self.active:
                        frame = await self.capture(name)
                if self.ports.review_request:
                    self.apply_review_request()
                if name not in self.active:
                    await asyncio.sleep(.2)
                    continue
                if self.ports.is_paused(name):
                    if not pause_reported:
                        await self.rpc(name, vehicle.hover)
                        self.ports.emit('pause_effective', uav_id=name)
                        pause_reported = True
                        self.pause_holds.add(name)
                        if self.active <= self.pause_holds | self.faults.keys():
                            self.ports.progress('paused')
                    await asyncio.sleep(.2)
                    continue
                if pause_reported:
                    self.ports.emit('resume_effective', uav_id=name)
                    self.pause_holds.discard(name)
                    if self.ports.phase == 'paused':
                        self.ports.progress('approaching' if self.approach else 'reviewing' if self.review else 'searching')
                    frame = await self.capture(name)
                    pause_reported = False
                if self.approach:
                    if self.approach.owner != name:
                        await asyncio.sleep(.2)
                    elif steps >= self.task.max_steps_per_uav:
                        self.finish_approach('approach_action_budget_exhausted', frame.position)
                    else:
                        frame = await self.approach_step(name, vehicle, frame, self.approach)
                        steps += 1
                    continue
                review = self.review
                if review and time.monotonic() >= review.expires_at:
                    self.release_review('review_expired')
                    review = None
                queued = self.detectors.get(name)
                if review and review.owner == name and (self.moves[name] or name in self.exhausted):
                    if queued is None or queued.done():
                        if self.last_review_frame.get(review.review_id, 0) >= 2:
                            self.release_review('review_inconclusive')
                        elif (review.owner == review.opening['uav_id'] and np.linalg.norm(
                              frame.target.position.to_numpy_array() - review.opening['camera_ned'])
                              < self.options.review_baseline_m):
                            if steps >= self.task.max_steps_per_uav:
                                self.release_review('review_action_budget_exhausted')
                            else:
                                frame = await self.move_for_review(name, vehicle, frame, review, blocked)
                                steps += 1
                        else:
                            frame = await self.review_candidate(name, vehicle, frame, review)
                    await asyncio.sleep(.2)
                elif steps < self.task.max_steps_per_uav:
                    frame = await self.search(name, vehicle, frame, previous, blocked)
                    steps += 1
                    if self.moves[name] and not self.review and not self.dispatch_blocked(name):
                        self.observe(frame)
                    await asyncio.sleep(.25)
                else:
                    self.exhausted.add(name)
                    if (self.review or not self.active <= self.exhausted | self.faults.keys()
                            or any(not pending.done() for pending in self.detectors.values())):
                        await asyncio.sleep(.2)
                    else:
                        self.budget_done = True
                        break
        except VehicleContact as error:
            self.collisions.add(name)
            self.fault(name, str(error))
        except Exception as error:
            self.fault(name, str(error))
        finally:
            try:
                await self.rpc(name, vehicle.hover)
            except Exception as error:
                self.fault(name, f'hover failed: {error}')
            self.ports.emit('vehicle_stopped', uav_id=name, moves=self.moves[name])

    def sample(self, name, readers):
        from uav_search.config import airsim_client

        if name not in readers:
            readers[name] = airsim_client(timeout_value=3)
        reader = readers[name]
        vehicle = self.vehicles[name]
        state = reader.getMultirotorState(vehicle_name=vehicle.name)
        return vehicle.world(state.kinematics_estimated.position), vehicle.collision_since_start(reader)

    async def monitor(self):
        readers = {}
        loop = asyncio.get_running_loop()
        next_health = 0.
        sample_id = 0
        with (self.output / 'fleet_telemetry.jsonl').open('w', encoding='utf-8') as handle:
            while not self.monitor_done:
                sample_id += 1
                positions = {}
                for name in sorted(self.airborne - self.faults.keys()):
                    try:
                        position, collision = await loop.run_in_executor(self.monitor_pool, self.sample, name, readers)
                        if not np.isfinite(position).all():
                            raise RuntimeError('invalid telemetry position')
                        positions[name] = position
                        self.positions[name] = position
                        handle.write(json.dumps(dict(sample_id=sample_id, monotonic=time.monotonic(), uav_id=name,
                                                     task_key=self.task.key, position_ned=position.tolist(), collision=collision)) + '\n')
                        if collision:
                            self.collisions.add(name)
                            self.fault(name, 'collision')
                        elif not self.vehicles[name].aircraft.contains(position):
                            self.safety_breach = True
                            self.fault(name, 'left assigned partition')
                    except Exception as error:
                        self.fault(name, f'telemetry unavailable: {error}')
                for index, (name, position) in enumerate(positions.items()):
                    other_positions = list(positions.items())[index + 1:]
                    for other, other_position in other_positions:
                        distance = float(np.linalg.norm(position - other_position))
                        self.minimum_distance = min(self.minimum_distance, distance)
                        if distance < self.task.min_separation_m:
                            self.safety_breach = True
                            self.fault(name, 'required separation breached')
                            self.fault(other, 'required separation breached')
                handle.flush()
                if positions and time.monotonic() >= next_health:
                    now = time.monotonic()
                    self.ports.emit('health_snapshot', phase=self.ports.phase, paused=self.ports.paused,
                                    paused_uavs=sorted(self.ports.paused_uavs),
                                    remaining_s=max(0., self.deadline - now), map_version=self.memory.version,
                                    positions_ned={name: point.tolist() for name, point in positions.items()},
                                    moves=self.moves.copy(), faults=self.faults.copy())
                    next_health = now + 3.
                await asyncio.sleep(.15)

    async def run(self):
        self.started_at = time.monotonic()
        self.deadline = self.started_at + self.task.timeout_s
        self.ports.progress('searching', uav_ids=list(self.vehicles))
        monitor = asyncio.create_task(self.monitor())
        try:
            await asyncio.gather(*(self.fly(name, vehicle) for name, vehicle in self.vehicles.items()))
            self.ports.finalizing = True
            if self.ports.pending_revision:
                self.ports.resolve_revision(False, 'task_stopped_before_handoff')
            if self.ports.review_request:
                self.ports.emit('review_request_rejected', command_id=self.ports.review_request.command_id,
                                reason='task_stopped_before_review')
                self.ports.review_request = None
            self.ports.progress('finalizing')
            await asyncio.gather(*self.detectors.values(), *self.semantic_jobs.values())
        finally:
            self.monitor_done = True
            await monitor
            self.platform.close()
            for pool in [self.monitor_pool, self.detection_pool, self.semantic_pool]:
                pool.shutdown()

        snapshot = self.memory.snapshot(None, time.monotonic())
        source_maps = {f'explored_{name}': local.explored for name, local in
                       (self.memory.local | self.memory.frozen_publishers).items()}
        np.savez_compressed(self.output / 'fleet_maps.npz', origin_ned=self.memory.origin, resolution_m=5.,
                            version=snapshot.version, exploration=snapshot.explored, obstacle=snapshot.occupied,
                            known_free=snapshot.known_free, attraction=snapshot.attraction[..., 0], **source_maps)
        reason = self.termination_reason()
        status = 'completed' if reason in ('cross_uav_confirmed', 'same_uav_confirmed', 'approach_completed') else reason
        if self.approach_result and status == self.approach_result['reason']:
            status = 'failed'
        result = dict(status=status, reason=reason,
                      run_id=self.ports.run_id, task_key=self.task.key, coordinate_system='scene_ned_m', moves=self.moves,
                      faults=self.faults, collisions=sorted(self.collisions),
                      minimum_separation_m=self.minimum_distance if math.isfinite(self.minimum_distance) else None,
                      map_version=snapshot.version, map_sources=snapshot.sources,
                      covered_voxels=int(np.count_nonzero(snapshot.explored)),
                      occupied_voxels=int(np.count_nonzero(snapshot.occupied)),
                      known_free_voxels=int(np.count_nonzero(snapshot.known_free)),
                      attraction_voxels=int(np.count_nonzero(snapshot.attraction[..., 0])),
                      confirmation=self.confirmation, approach=self.approach_result)
        self.ports.artifact_index.update(telemetry='fleet_telemetry.jsonl', maps='fleet_maps.npz',
                                         events='fleet_events.jsonl', result='fleet_result.json', assignments='fleet_assignments.json')
        (self.output / 'fleet_assignments.json').write_text(json.dumps([asdict(task) for task in self.assignments],
                                                                      ensure_ascii=False, indent=2) + '\n')
        (self.output / 'fleet_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        self.ports.finish(result)
        return result

    def termination_reason(self):
        if self.collisions or self.safety_breach:
            return 'safety_stop'
        if self.ports.cancelled:
            return 'cancelled'
        if self.approach_result:
            return 'approach_completed' if self.approach_result['success'] else self.approach_result['reason']
        if self.confirmation and self.task.completion_mode == 'confirm':
            views = self.confirmation['evidence']
            return 'cross_uav_confirmed' if views[0]['uav_id'] != views[1]['uav_id'] else 'same_uav_confirmed'
        if self.active <= self.faults.keys():
            return 'unable_to_continue'
        return 'budget_exhausted'


def run_fleet(task, options, output, detector_device, semantic_device, *, inbox=None, exercise=None):
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'fleet_events.jsonl').open('x', encoding='utf-8') as handle:
        def write_event(event):
            handle.write(json.dumps(event, ensure_ascii=False) + '\n')
            handle.flush()

        ports = FleetPorts(write_event)
        ports.activate(task)
        runner = FleetSearch(task, options, output, ports, detector_device, semantic_device)

        async def run_with_adapters():
            from uav_search.fleet_inbox import follow_commands

            adapters = []
            if inbox:
                adapters.append(asyncio.create_task(follow_commands(ports, inbox)))
            if exercise:
                adapters.append(asyncio.create_task(exercise(runner)))
            try:
                return await runner.run()
            finally:
                for adapter in adapters:
                    adapter.cancel()
                await asyncio.gather(*adapters, return_exceptions=True)

        return asyncio.run(run_with_adapters())
