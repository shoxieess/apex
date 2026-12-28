"""Waypoint-synchronized physical AirSim branches with paired sensing noise."""

import asyncio
import hashlib
import math
from dataclasses import replace
from itertools import combinations

import airsim
import numpy as np

from uav_search.action_branch import Flight, vector
from uav_search.apex_branch_map import SemanticMap
from uav_search.fleet_airsim import ObservationSyncError, VehicleContact, heading_error
from uav_search.fleet_search import endpoint_at
from uav_search.train_fleet import TURNS


class ViewBank:
    """Within one rollout, reuse perception for identical (aircraft, pose, tick) only.

    Each arm still flies, checks depth and obtains new RGB-D. This cache does not
    contain decisions, map states, terminal labels or localization coordinates.
    """

    def __init__(self, detector):
        self.base = detector
        self.frames = {}
        self.responses = {}
        self.segments = {}

    def describe(self, frame, task):
        digest = hashlib.sha256(frame.png).digest()
        if digest not in self.responses:
            self.responses[digest] = self.base.describe(frame, task)
        return self.responses[digest]

    def semantics(self, frame, task, desc):
        key = (hashlib.sha256(frame.png).digest(), desc['response'])
        if key not in self.segments:
            self.segments[key] = self.base.semantics(frame, task, desc)
        return self.segments[key]

    def locate(self, frames, label):
        return self.base.locate(frames, label)


def pose_key(tick, n, position, yaw):
    return (tick, n, *np.round(position, 5), round(yaw % 360, 5))


class WaypointFlight(Flight):
    def __init__(self, task, options, detector, actor, reference, step_seconds):
        super().__init__(task, options, ViewBank(detector), actor, reference)
        self.seconds = step_seconds
        self.primary_bank = self.detector

    async def write_poses(self, poses):
        states = {}
        for n, (pos, yaw) in poses.items():
            v = self.vehicles[n]
            k = airsim.KinematicsState()
            k.position = airsim.Vector3r(*(pos - v.offset).tolist())
            k.orientation = airsim.to_quaternion(0, 0, math.radians(yaw))
            states[n] = k
            await self.platform.call(n, v.client.simSetKinematics, k, True, v.name)
        readback = await self.kinematics()
        delta = max(float(np.abs(vector(readback[n]) - vector(k)).max()) for n, k in states.items())
        if not math.isfinite(delta) or delta > 1e-5:
            raise ObservationSyncError('Waypoint write-back failed')

    async def observe(self, tick, poses, numbers):
        # Paused AirSim updates kinematics before camera transforms. Advance
        # rendering and check the actual optical pose before admitting a view.
        for attempt in range(4):
            await self.write_poses(poses)
            await self.pause(False)
            await asyncio.sleep(0.15 + 0.05 * attempt)
            await self.pause(True)
            try:
                frames = await self.images(numbers)
            except ObservationSyncError:
                if attempt == 3:
                    raise
                continue
            check = {}
            for n, f in frames.items():
                pos, yaw = poses[n]
                angle = math.radians(yaw)
                expected = pos + 0.92 * np.array([math.cos(angle), math.sin(angle), 0.0])
                pitch, roll, heading = airsim.to_eularian_angles(f.target.orientation)
                check[n] = {
                    'camera_m': math.dist(f.target.position.to_numpy_array(), expected),
                    'body_m': math.dist(f.position, pos),
                    'angle_deg': max(
                        abs(heading_error(math.degrees(heading), yaw)),
                        abs(math.degrees(pitch) - self.options.camera_pitch_deg),
                        abs(math.degrees(roll)),
                    ),
                }
            if all(max(x['body_m'], x['camera_m']) <= 0.15 and x['angle_deg'] <= 1.5 for x in check.values()):
                break
        else:
            raise ObservationSyncError(f'Camera failed to settle: {check}')
        await self.write_poses(poses)
        selected = {}
        for n, live in frames.items():
            pos, yaw = poses[n]
            key = pose_key(tick, n, pos, yaw)
            check[n]['reused'] = key in self.detector.frames
            old = self.detector.frames.setdefault(key, live)
            check[n]['fresh_digest'] = hashlib.sha256(live.png).hexdigest()
            check[n]['input_digest'] = hashlib.sha256(old.png).hexdigest()
            # The down-facing target camera excludes the other drone at the
            # same altitude. Retain a consistent logical exposure order.
            selected[n] = replace(
                old,
                position=pos.copy(),
                yaw_deg=yaw,
                sequence=2 * tick + 1,
                sim_time_ns=int(1e9 * (1 + tick * self.seconds)) + self.names.index(n),
            )
        return selected, check

    async def start(self, seed):
        await self.both('start')
        offsets = np.random.default_rng(seed).integers(-10, 11, len(self.names))
        poses = {}
        for (n, v), offset in zip(self.vehicles.items(), offsets, strict=True):
            await self.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await self.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
            if abs(v.fov['0'] - 90) > 0.01:
                raise ValueError('Wrong camera FOV')
            poses[n] = (
                np.array([*v.aircraft.spawn_ned[:2], self.task.cruise_z], float),
                float(v.aircraft.initial_heading_deg + offset),
            )
        await self.both('hover')
        await self.pause(True)
        numbers = dict.fromkeys(self.names, 0)
        try:
            frames, _ = await self.observe(0, poses, numbers)
        except ObservationSyncError:
            # A launch near uneven terrain can leave the old hover controller
            # fighting the calibrated pose. Stabilize before the first exposure.
            print('Resetting takeoff setpoint', seed, flush=True)
            await self.write_poses(poses)
            await self.hold_heading({n: pose[1] for n, pose in poses.items()}, 2.0)
            frames, _ = await self.observe(0, poses, numbers)
        memory = SemanticMap(self.task)
        self.initial = await memory.commit(self.detector, self.task, frames, dict.fromkeys(self.names), 0.0)
        return frames, numbers, memory

    async def hold_heading(self, headings, duration):
        async def hold(n, v):
            def stop():
                v.client.moveByVelocityAsync(
                    0.0,
                    0.0,
                    0.0,
                    duration,
                    yaw_mode=airsim.YawMode(False, headings[n]),
                    vehicle_name=v.name,
                ).get()

            await self.platform.call(n, stop)

        await self.pause(False)
        await asyncio.gather(*(hold(n, v) for n, v in self.vehicles.items()))
        await self.pause(True)

    async def restore(self, fork):
        # SimpleFlight keeps the last arm's hover setpoint, and a straight move may
        # skip rotation entirely. Flush that setpoint and render before using depth.
        await super().restore(fork)
        await self.hold_heading({n: f.yaw_deg for n, f in fork.frames.items()}, 0.35)
        for attempt in range(4):
            await super().restore(fork)
            await self.pause(False)
            await asyncio.sleep(0.15 + 0.03 * attempt)
            await self.pause(True)
            try:
                rendered = await self.images(dict(fork.numbers))
            except ObservationSyncError:
                if attempt == 3:
                    raise
                continue
            mismatch = max(
                math.dist(
                    frame.target.position.to_numpy_array(), fork.frames[n].target.position.to_numpy_array()
                )
                for n, frame in rendered.items()
            )
            if mismatch >= 0.15:
                print(
                    'Restore mismatch',
                    [
                        (
                            n,
                            frame.position.tolist(),
                            frame.yaw_deg,
                            frame.target.position.to_numpy_array().tolist(),
                            fork.frames[n].target.position.to_numpy_array().tolist(),
                        )
                        for n, frame in rendered.items()
                    ],
                    flush=True,
                )
            if mismatch < 0.15:
                return await super().restore(fork)
        raise ObservationSyncError(f'Camera mismatch on restore {mismatch}')

    async def execute_move(self, n, start, d, numbers):
        v = self.vehicles[n]
        yaw = heading_error(start.yaw_deg + TURNS[d.action], 0)
        end = endpoint_at(start.position, yaw, self.options.step_m, self.task.cruise_z)
        heading = yaw
        for _ in range(5):
            await self.platform.call(n, v.face, heading)
            turned = await self.capture(self.platform, n, numbers)
            if abs(heading_error(turned.yaw_deg, heading)) > 6:
                continue
            actual, reason = await self.platform.call(n, v.move, turned, end)
            if reason == 'movement_outside_camera_heading':
                # Reorient and acquire new safety depth. Never suppress a blocker.
                dx, dy, _ = end - actual
                heading = math.degrees(math.atan2(dy, dx))
                await asyncio.sleep(0.15)
            elif reason != 'stale_depth_or_pose':
                break
        else:
            raise ObservationSyncError('Turn did not settle')
        if reason == 'movement_timeout':
            raise ObservationSyncError(reason)
        target = start.position if reason else end
        return (target, yaw), {
            'actor_eligible': True,
            'teacher_eligible': True,
            'blocked': reason,
            'moved_m': math.dist(actual, start.position),
        }

    async def advance(self, frames, ds, numbers, event):
        await self.pause(False)
        results = await asyncio.gather(
            *(self.execute_move(n, frames[n], ds[n], numbers) for n in self.names), return_exceptions=True
        )
        violation = next((str(r) for r in results if isinstance(r, VehicleContact)), None)
        if violation:
            await self.pause(True)
            return results, frames, violation, self.seconds
        for r in results:
            if isinstance(r, BaseException):
                raise r
        await self.both('hover')
        await self.pause(True)
        raw = await self.kinematics()
        poses = {n: r[0] for n, r in zip(self.names, results, strict=True)}
        positions = {n: self.vehicles[n].world(k.position) for n, k in raw.items()}
        corrections = {n: math.dist(positions[n], p[0]) for n, p in poses.items()}
        event['waypoint_error_m'] = corrections
        if (
            not all(self.vehicles[n].aircraft.contains(p) for n, p in positions.items())
            or any(math.dist(a, b) < self.task.min_separation_m for a, b in combinations(positions.values(), 2))
        ):
            return results, frames, 'partition or separation', self.seconds
        if max(corrections.values()) > 2.5:
            raise ObservationSyncError(f'Excess waypoint drift {corrections}')
        after, event['sensors'] = await self.observe(event['tick'] + 1, poses, numbers)
        return results, after, None, self.seconds
