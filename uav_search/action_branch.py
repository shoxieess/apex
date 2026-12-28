"""Branch two AirSim UAVs at one decision and fly the remaining policy again."""

import asyncio
import copy
import hashlib
import math
import time
from dataclasses import dataclass, replace

import numpy as np
import torch

from uav_search.apex_branch_map import SemanticMap
from uav_search.chain_credit import distribution, impact
from uav_search.fleet_airsim import FleetAirSim, VehicleContact
from uav_search.fleet_mappo import BailianDecisionTeacher, Transition
from uav_search.fleet_search import endpoint_at
from uav_search.train_fleet import TURNS, AirSimSearch, Episode


class BranchTeacher(BailianDecisionTeacher):
    question = (
        'Did this action contribute to the joint search for the stated object? Judge this individual '
        'action in hindsight. Credit intermediate moves enabling a later localization, mapping a useful '
        'landmark, narrowing the search, or using a peer map observation. A peer source must precede the '
        'response. delta is the response probability with minus without that source. Visibility alone '
        'is insufficient. Consider spatial consistency, downstream use and novel views. A single DINO '
        'localization can be wrong. Score redundant or blocked moves low. Give 0.5 or higher only for '
        'concrete contributions. Do not use future information as if available at decision time.'
    )


def choose(events, scores, threshold):
    candidates = []
    for event in events[:-1]:
        for a in event['actions']:
            if a['blocked'] or len(a['legal']) < 2 or a['tick'] == 0:
                continue
            score = scores.get(a['id'], 0.0)
            if score >= threshold:
                candidates.append((score, a['id'], a))
    if not candidates:
        return None
    return max(candidates, key=lambda t: t[:2])[2]


def vector(k):
    return np.concatenate(
        [
            getattr(k, key).to_numpy_array()
            for key in (
                'position',
                'orientation',
                'linear_velocity',
                'angular_velocity',
                'linear_acceleration',
                'angular_acceleration',
            )
        ]
    )


@dataclass
class Fork:
    kinematics: dict
    frames: dict
    numbers: dict
    memory: SemanticMap
    elapsed: float
    tick: int
    state: torch.Tensor
    decisions: dict


def fingerprint(state):
    return hashlib.sha256(state.numpy().tobytes()).hexdigest()


class Flight(AirSimSearch):
    def __init__(self, task, options, detector, actor, reference):
        super().__init__(task, options, detector, actor, reference)
        self.platform = FleetAirSim(task, options.camera_pitch_deg)
        self.vehicles = self.platform.vehicles
        self.names = list(self.vehicles)
        self.forks = {}
        self.alts = {}

    async def both(self, method, *args):
        return await asyncio.gather(
            *(self.platform.call(n, getattr(v, method), *args) for n, v in self.vehicles.items())
        )

    async def pause(self, value):
        n = self.names[0]
        c = self.vehicles[n].client
        await self.platform.call(n, c.simPause, value)
        if await self.platform.call(n, c.simIsPause) != value:
            raise RuntimeError('Pause state mismatch')

    async def kinematics(self):
        return {
            n: await self.platform.call(n, v.client.simGetGroundTruthKinematics, v.name)
            for n, v in self.vehicles.items()
        }

    async def restore(self, fork):
        await self.pause(True)
        for n, v in self.vehicles.items():
            await self.platform.call(
                n, v.client.simSetKinematics, copy.deepcopy(fork.kinematics[n]), True, v.name
            )
        state = await self.kinematics()
        err = max(float(np.abs(vector(k) - vector(fork.kinematics[n])).max()) for n, k in state.items())
        if not math.isfinite(err) or err > 1e-5:
            raise ValueError(f'AirSim did not restore kinematics: {err}')
        return err

    async def images(self, numbers):
        return dict(
            zip(
                self.names,
                await asyncio.gather(*(self.capture(self.platform, n, numbers) for n in self.names)),
            )
        )

    async def start(self, seed):
        await self.both('start')
        offsets = np.random.default_rng(seed).integers(-10, 11, len(self.names))
        for n, v in self.vehicles.items():
            await self.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await self.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
            if abs(v.fov['0'] - 90) > 0.01:
                raise ValueError('Camera FOV mismatch')
        await asyncio.gather(
            *(
                self.platform.call(n, v.face, float(v.aircraft.initial_heading_deg + offset))
                for (n, v), offset in zip(self.vehicles.items(), offsets)
            )
        )
        await self.both('hover')
        numbers = dict.fromkeys(self.names, 0)
        frames = await self.images(numbers)
        await self.pause(True)
        memory = SemanticMap(self.task)
        self.initial = await memory.commit(self.detector, self.task, frames, dict.fromkeys(self.names), 0.0)
        return frames, numbers, memory

    def decide(self, frames, memory, clock, tick, exclude=None):
        masks = {
            n: np.array(
                [
                    self.vehicles[n].aircraft.contains(
                        endpoint_at(f.position, f.yaw_deg + t, self.options.step_m, self.task.cruise_z),
                        margin=1.5,
                    )
                    for t in TURNS
                ]
            )
            for n, f in frames.items()
        }
        snap, inputs, peers, clues = memory.inputs(frames, self.controller, clock, exclude)
        # Common random numbers, indexed by tick rather than the order in which branches run.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.sample_seed * 100 + tick)
            state, ds = self.controller.joint(
                snap, inputs, frames, memory.memory.origin, masks, self.ep_id, tick, self.greedy
            )
        return state, ds, peers, clues

    @torch.no_grad()
    def edges(self, frames, memory, clock, tick, state, ds, peers):
        result = {}
        logits = self.controller(state)
        for n, keys in peers.items():
            d = ds[n]
            if not d:
                continue
            i = self.names.index(n)
            p = distribution(logits[i], d)
            result[d.action_id] = []
            for key in keys:
                alt = self.decide(frames, memory, clock, tick, key)[0]
                q = distribution(self.controller(alt)[i], d)
                self.alts[d.action_id, key] = alt
                result[d.action_id].append(dict(source=key, **impact(p, q, d.action)))
        return result

    async def advance(self, frames, ds, numbers, event):
        await self.pause(False)
        started = time.monotonic()
        results = await asyncio.gather(
            *(self.act(self.platform, n, frames[n], ds[n], numbers) for n in self.names),
            return_exceptions=True,
        )
        for r in results:
            if isinstance(r, BaseException) and not isinstance(r, VehicleContact):
                raise r
        violation = next((str(r) for r in results if isinstance(r, VehicleContact)), None)
        if not violation:
            await self.both('hover')
            after = await self.images(numbers)
            if math.dist(*(f.position for f in after.values())) < self.task.min_separation_m:
                violation = 'minimum separation'
        else:
            after = frames
        await self.pause(True)
        return results, after, violation, time.monotonic() - started

    async def fly(self, initial, fork=None, change=None):
        is_main = fork is None
        timeline, steps = [], []
        elapsed, tick = 0.0, 0
        hit = violation = None
        if is_main:
            frames, numbers, memory = initial
            err = None
        else:
            frames, numbers, memory = fork.frames, dict(fork.numbers), copy.deepcopy(fork.memory)
            elapsed, tick = fork.elapsed, fork.tick
            err = await self.restore(fork)
        limit = self.task.timeout_s
        while tick < self.task.max_steps_per_uav and elapsed < limit:
            state, ds, peers, clues = self.decide(frames, memory, elapsed, tick)
            if not all(ds.values()):
                raise RuntimeError('No reachable action')
            if is_main and not self.greedy:
                self.forks[tick] = Fork(
                    await self.kinematics(),
                    frames,
                    dict(numbers),
                    copy.deepcopy(memory),
                    elapsed,
                    tick,
                    state,
                    ds,
                )
            if fork and tick == fork.tick:
                if not torch.equal(state, fork.state) or any(
                    ds[n].action != fork.decisions[n].action for n in ds
                ):
                    raise ValueError('Forked policy inputs or sampled actions differ')
                if change:
                    n, action = change
                    if not ds[n].mask[action] or action == ds[n].action:
                        raise ValueError('Invalid replacement')
                    ds[n] = replace(ds[n], action=action)
            edges = self.edges(frames, memory, elapsed, tick, state, ds, peers) if is_main else {}
            event = {
                'tick': tick,
                'input_hash': fingerprint(state),
                'actions': [],
                'peer_effects': edges,
                'peaks': sorted(clues, key=lambda x: -x['confidence'])[:5],
            }
            results, after, violation, duration = await self.advance(frames, ds, numbers, event)
            elapsed += duration
            feedback = {}
            for n, r in zip(self.names, results):
                d = ds[n]
                feedback[n] = (
                    {'actor_eligible': True, 'teacher_eligible': False, 'blocked': violation}
                    if violation
                    else r[1]
                )
                event['actions'].append(
                    {
                        'id': d.action_id,
                        'uav': n,
                        'tick': tick,
                        'action': d.action,
                        'turn': TURNS[d.action],
                        'legal': np.flatnonzero(d.mask).tolist(),
                        'blocked': feedback[n]['blocked'],
                        'xyz': frames[n].position.tolist(),
                        'yaw': frames[n].yaw_deg,
                        'end': after[n].position.tolist(),
                        'visible_peer_sources': peers[n],
                    }
                )
            steps.append(Transition(ds, state, 0.0, 0.0, feedback))
            timeline.append(event)
            tick += 1
            if violation:
                break
            hit = self.detector.locate(after, self.task.detector_labels[0])
            if hit:
                event['localization'] = dict(hit, source=ds[hit['uav']].action_id)
                break
            if tick < self.task.max_steps_per_uav and elapsed < limit:
                event['map'] = await memory.commit(
                    self.detector, self.task, after, {n: d.action_id for n, d in ds.items()}, elapsed
                )
            frames = after
        error = math.dist(hit['point_ned'], self.reference) if hit else None
        success = bool(hit and error < 10 and elapsed <= limit)
        return Episode(
            steps,
            timeline,
            0.0,
            {
                'ticks': tick,
                'elapsed': elapsed,
                'correct_localization': success,
                'confirmation': hit,
                'error_m': error,
                'capped_seconds': elapsed if success else limit,
                'safety_violation': violation,
                'restore_error': err,
            },
        )

    async def close(self):
        try:
            if all(v.client for v in self.vehicles.values()):
                await self.pause(False)
                await self.both('hover')
        finally:
            self.platform.close()
