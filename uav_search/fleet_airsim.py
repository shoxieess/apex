"""Named AirSim vehicles and frame conversion for the simulation fleet."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import math
import time

import airsim
import numpy as np
from PIL import Image

from uav_search.config import airsim_client
from uav_search.to_map_numpy import depth_image_to_world_points


@dataclass(frozen=True)
class DepthView:
    depth: np.ndarray
    position: airsim.Vector3r
    orientation: airsim.Quaternionr
    fov: float


@dataclass(frozen=True)
class Observation:
    uav_id: str
    sequence: int
    captured_at: float
    sim_time_ns: int
    rgb: Image.Image
    png: bytes
    target: DepthView
    forward: DepthView
    position: np.ndarray
    yaw_deg: float

    @property
    def key(self):
        return f'{self.uav_id}-{self.sequence}'


def configure_scene(settings, assignment, port):
    settings = dict(settings, ApiServerPort=port)
    settings['Vehicles'] = {
        uav.vehicle_name: dict(VehicleType='SimpleFlight', X=uav.spawn_ned[0], Y=uav.spawn_ned[1],
                              Z=uav.spawn_ned[2], Yaw=0)
        for uav in assignment.aircraft
    }
    if len(assignment.aircraft) > 2:
        defaults = settings.get('CameraDefaults', {})
        captures = []
        for capture in defaults.get('CaptureSettings', []):
            width, height = capture.get('Width', 512), capture.get('Height', 512)
            if capture.get('ImageType') == 0 and max(width, height) > 512:
                scale = 512 / max(width, height)
                capture = dict(capture, Width=round(width * scale), Height=round(height * scale))
            captures.append(capture)
        settings['CameraDefaults'] = dict(defaults, CaptureSettings=captures)
    return settings


def heading_error(actual, desired):
    return (actual - desired + 180) % 360 - 180


class VehicleContact(RuntimeError):
    pass


class ObservationSyncError(RuntimeError):
    pass


class Vehicle:
    """Each instance is used only on its dedicated RPC thread."""

    def __init__(self, aircraft, altitude, pitch_deg):
        self.aircraft = aircraft
        self.altitude = altitude
        self.pitch_deg = pitch_deg
        self.name = aircraft.vehicle_name
        self.offset = np.array(aircraft.spawn_ned, dtype=float)
        self.client = None
        self.controlled = False
        self.initial_contact_ns = 0
        self.translation_speed_mps = 2.5
        self.fov = {}

    def connect(self):
        self.client = airsim_client(timeout_value=25)
        if self.name not in self.client.listVehicles():
            raise RuntimeError(f'AirSim vehicle {self.name} is unavailable')

    def world(self, position):
        return self.offset + position.to_numpy_array()

    def state(self):
        state = self.client.getMultirotorState(vehicle_name=self.name).kinematics_estimated
        position = self.world(state.position)
        yaw = math.degrees(airsim.to_eularian_angles(state.orientation)[2])
        if not np.isfinite(position).all() or not math.isfinite(yaw):
            raise RuntimeError(f'Invalid vehicle pose for {self.name}')
        return position, yaw

    def collided(self):
        return self.collision_since_start(self.client)

    def collision_since_start(self, client):
        # AirSim retains the spawned vehicle's last terrain contact after takeoff.
        return client.simGetCollisionInfo(vehicle_name=self.name).time_stamp > self.initial_contact_ns

    def start(self):
        self.connect()
        self.initial_contact_ns = self.client.simGetCollisionInfo(vehicle_name=self.name).time_stamp
        self.client.enableApiControl(True, vehicle_name=self.name)
        self.controlled = True
        if not self.client.armDisarm(True, vehicle_name=self.name):
            raise RuntimeError(f'AirSim could not arm {self.name}')
        self.client.takeoffAsync(timeout_sec=9, vehicle_name=self.name).get()
        reached_altitude = self.client.moveToZAsync(float(self.altitude - self.offset[2]), 3, timeout_sec=22,
                                                    vehicle_name=self.name).get()
        if not reached_altitude:
            raise RuntimeError(f'{self.name} did not reach cruise altitude')
        for camera, pitch, fov in [('0', self.pitch_deg, 75), ('1', 0, 90)]:
            self.client.simSetCameraPose(camera, airsim.Pose(
                airsim.Vector3r(.46, 0, 0), airsim.to_quaternion(math.radians(pitch), 0, 0)
            ), vehicle_name=self.name)
            self.client.simSetCameraFov(camera, fov, vehicle_name=self.name)
            self.fov[camera] = self.client.simGetCameraInfo(camera, vehicle_name=self.name).fov
        self.face(self.aircraft.initial_heading_deg)
        position, _ = self.state()
        contact = self.client.simGetCollisionInfo(vehicle_name=self.name)
        new_contact = contact.time_stamp > self.initial_contact_ns
        if new_contact:
            raise VehicleContact(f'{self.name} preflight contact with {contact.object_name} at {contact.time_stamp}')
        if abs(position[2] - self.altitude) > 1.5:
            raise RuntimeError(f'{self.name} failed preflight altitude check: {position.tolist()}')
        return position

    def face(self, yaw_deg):
        _, actual = self.state()
        if abs(heading_error(actual, yaw_deg)) > 4:
            self.client.rotateToYawAsync(yaw_deg, timeout_sec=8, margin=3, vehicle_name=self.name).get()

    def _depth_view(self, response, camera):
        if response.width < 1 or response.height < 1 or response.time_stamp <= 0:
            raise RuntimeError(f'Missing {camera} depth for {self.name}')
        depth = airsim.get_pfm_array(response)
        position = self.world(response.camera_position)
        orientation = response.camera_orientation
        quaternion = [orientation.x_val, orientation.y_val, orientation.z_val, orientation.w_val]
        if (not np.isfinite(position).all() or not np.isfinite(quaternion).all()
                or not .98 <= np.linalg.norm(quaternion) <= 1.02):
            raise RuntimeError(f'Invalid camera pose for {self.name}')
        return DepthView(depth, airsim.Vector3r(*position.tolist()), orientation, self.fov[camera])

    def capture(self, sequence):
        started_at = time.monotonic()
        rgb, target, forward = self.client.simGetImages([
            airsim.ImageRequest('0', airsim.ImageType.Scene, False, True),
            airsim.ImageRequest('0', airsim.ImageType.DepthPlanar, True, False),
            airsim.ImageRequest('1', airsim.ImageType.DepthPlanar, True, False),
        ], vehicle_name=self.name)
        position, yaw = self.state()
        if (min(rgb.time_stamp, target.time_stamp, forward.time_stamp) <= 0
                or max(abs(rgb.time_stamp - response.time_stamp) for response in (target, forward)) > 150_000_000
                or time.monotonic() - started_at > 2.5):
            raise ObservationSyncError(f'Out-of-sync RGB-D or pose for {self.name}')
        image = Image.open(io.BytesIO(rgb.image_data_uint8)).convert('RGB')
        target_view, forward_view = self._depth_view(target, '0'), self._depth_view(forward, '1')
        if any(np.linalg.norm(view.position.to_numpy_array() - position) > 2 for view in (target_view, forward_view)):
            raise ObservationSyncError(f'Camera/vehicle pose disagreement for {self.name}: '
                                       f'{target_view.position.to_numpy_array()} vs {position}')
        return Observation(self.aircraft.uav_id, sequence, started_at, target.time_stamp,
                           image, rgb.image_data_uint8, target_view, forward_view, position, yaw)

    def move(self, observation, endpoint):
        position, yaw = self.state()
        if (time.monotonic() - observation.captured_at > 2.5
                or np.linalg.norm(observation.position - position) > .6
                or abs(heading_error(observation.yaw_deg, yaw)) > 5):
            return position, 'stale_depth_or_pose'
        if self.collided():
            raise VehicleContact(f'{self.name} reported a collision before translation')
        if (not self.aircraft.contains(position) or not self.aircraft.contains(endpoint, margin=1.5)
                or max(abs(position[2] - self.altitude), abs(endpoint[2] - self.altitude)) > 1.5):
            return position, 'unsafe_vehicle_state_or_partition'
        reason = corridor_blocker(observation.forward, position, endpoint)
        if reason:
            return position, reason
        local = endpoint - self.offset
        reached = self.client.moveToPositionAsync(*local.tolist(), self.translation_speed_mps, timeout_sec=10,
                                                  yaw_mode=airsim.YawMode(False, yaw), vehicle_name=self.name).get()
        if self.collided():
            raise VehicleContact(f'{self.name} reported a collision during translation')
        return self.state()[0], None if reached else 'movement_timeout'

    def hover(self):
        if self.controlled:
            self.client.hoverAsync(vehicle_name=self.name).get()


class FleetAirSim:
    """One RPC thread per named vehicle and a shared limit on RGB-D rendering."""

    def __init__(self, assignment, camera_pitch):
        self.vehicles = {uav.uav_id: Vehicle(uav, assignment.cruise_z, camera_pitch) for uav in assignment.aircraft}
        self.pools = {name: ThreadPoolExecutor(1, thread_name_prefix=f'fleet-{name}') for name in self.vehicles}
        self.capture_slots = asyncio.Semaphore(2)

    async def call(self, uav_id, method, *args):
        return await asyncio.get_running_loop().run_in_executor(self.pools[uav_id], method, *args)

    async def capture(self, uav_id, sequence):
        async with self.capture_slots:
            return await self.call(uav_id, self.vehicles[uav_id].capture, sequence)

    def close(self):
        for pool in self.pools.values():
            pool.shutdown()


def check_fleet_platform(assignment, camera_pitch):
    platform = FleetAirSim(assignment, camera_pitch)

    async def check(uav_id, vehicle):
        result = dict(uav_id=uav_id, vehicle_name=vehicle.name, ready=False)
        try:
            await platform.call(uav_id, vehicle.start)
            frame = await platform.capture(uav_id, 1)
            heading = (frame.yaw_deg + 37 + 180) % 360 - 180
            await platform.call(uav_id, vehicle.face, heading)
            position, yaw = await platform.call(uav_id, vehicle.state)
            collision = await platform.call(uav_id, vehicle.collided)
            valid_depth = int(np.count_nonzero(np.isfinite(frame.target.depth) & (frame.target.depth > 0)))
            result.update(position_ned=position.tolist(), rgb_size=list(frame.rgb.size),
                          depth_shape=list(frame.target.depth.shape), valid_depth_pixels=valid_depth,
                          commanded_yaw_deg=heading, observed_yaw_deg=yaw, collision=collision)
            result['ready'] = (not collision and vehicle.aircraft.contains(position) and valid_depth > 0
                               and abs(heading_error(yaw, heading)) <= 8
                               and abs(heading_error(yaw, frame.yaw_deg)) >= 20)
        except Exception as error:
            result['reason'] = str(error)
        finally:
            try:
                await platform.call(uav_id, vehicle.hover)
            except Exception as error:
                result.update(ready=False, hover_error=str(error))
        return result

    async def run():
        return await asyncio.gather(*(check(name, vehicle) for name, vehicle in platform.vehicles.items()))

    try:
        results = asyncio.run(run())
        return dict(ready=all(result['ready'] for result in results), coordinate_system='scene_ned_m',
                    fleet_size=len(results), vehicles=results)
    finally:
        platform.close()


def corridor_blocker(view, start, end):
    depth = view.depth
    h, w = depth.shape
    core = depth[h//3:2*h//3, w//3:2*w//3]
    if (np.isfinite(core) & (core > 0)).mean() < .90:
        return 'invalid_forward_depth'
    displacement = np.asarray(end) - start
    distance = np.linalg.norm(displacement)
    if distance < .1:
        return 'no_forward_progress'
    unit = displacement / distance
    camera_yaw = airsim.to_eularian_angles(view.orientation)[2]
    if float(unit[:2] @ [math.cos(camera_yaw), math.sin(camera_yaw)]) < .97:
        return 'movement_outside_camera_heading'
    points = depth_image_to_world_points(depth, view.fov, view.position, view.orientation)
    points = points[np.isfinite(points).all(axis=1)] - start
    along = points @ unit
    relevant = (along > 0) & (along <= distance + 1.8)
    radial = points[relevant] - along[relevant, None] * unit
    if np.any(np.linalg.norm(radial, axis=1) < 1.5):
        return 'depth_obstacle_in_corridor'
    return None
