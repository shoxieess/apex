"""In-process integration boundary for the fleet runner and future adapters."""

from collections import deque
from dataclasses import dataclass, field, replace
from math import isfinite, hypot
from time import monotonic, time
from typing import Callable
from uuid import uuid4


@dataclass(frozen=True)
class Aircraft:
    uav_id: str
    vehicle_name: str
    spawn_ned: tuple[float, float, float]
    region_xy: tuple[float, float, float, float]
    initial_heading_deg: float

    def contains(self, point, margin=0):
        north_min, east_min, north_max, east_max = self.region_xy
        return (north_min + margin <= point[0] <= north_max - margin
                and east_min + margin <= point[1] <= east_max - margin)

    def separation(self, other):
        n0, e0, n1, e1 = self.region_xy
        a, b, c, d = other.region_xy
        return hypot(max(n0-c, a-n1, 0), max(e0-d, b-e1, 0))


@dataclass(frozen=True)
class TaskAssignment:
    mission_id: str
    task_id: str
    task_revision: int
    target_id: str
    description: str
    detector_labels: tuple[str, ...]
    aircraft: tuple[Aircraft, ...]
    max_steps_per_uav: int
    timeout_s: float
    min_separation_m: float
    cruise_z: float
    map_origin_ned: tuple[float, float, float]
    completion_mode: str = 'confirm'
    expires_at: float | None = None
    approach_distance_m: float = 10.
    priority: int = 0
    upstream_plan_node: str | None = None
    coordinate_system: str = 'scene_ned_m'

    def __post_init__(self):
        if (not all(isinstance(value, str) and value.strip() for value in
                    (self.mission_id, self.task_id, self.target_id, self.description, *self.detector_labels))
                or not self.detector_labels or type(self.task_revision) is not int or self.task_revision < 1
                or type(self.max_steps_per_uav) is not int or self.max_steps_per_uav < 1
                or not all(isfinite(value) for value in (self.timeout_s, self.min_separation_m, self.cruise_z))
                or self.timeout_s <= 0 or self.min_separation_m <= 0
                or self.expires_at is not None and not isfinite(self.expires_at)):
            raise ValueError('Invalid task identity, target, budget or separation')
        if len(self.map_origin_ned) != 3 or not all(isfinite(value) for value in self.map_origin_ned):
            raise ValueError('Invalid NED map origin')
        if (type(self.priority) is not int or self.coordinate_system != 'scene_ned_m'
                or self.upstream_plan_node is not None and not isinstance(self.upstream_plan_node, str)):
            raise ValueError('Invalid planner priority, node or coordinate system')
        if (self.completion_mode not in ('confirm', 'approach') or not isfinite(self.approach_distance_m)
                or self.approach_distance_m <= 0):
            raise ValueError('Invalid completion mode or approach distance')
        origin_n, origin_e, origin_z = self.map_origin_ned
        if not origin_z + 5 <= self.cruise_z < origin_z + 45:
            raise ValueError('Cruise altitude is outside the map')
        if not self.aircraft or len({uav.uav_id for uav in self.aircraft}) != len(self.aircraft) or len({
            uav.vehicle_name for uav in self.aircraft
        }) != len(self.aircraft):
            raise ValueError('Unique aircraft and AirSim vehicle names are required')
        for index, uav in enumerate(self.aircraft):
            if (not uav.uav_id or not uav.uav_id.isascii() or not uav.uav_id.isalnum()
                    or not uav.vehicle_name or len(uav.spawn_ned) != 3 or len(uav.region_xy) != 4
                    or not all(isfinite(v) for v in (*uav.region_xy, *uav.spawn_ned, uav.initial_heading_deg))):
                raise ValueError(f'Invalid aircraft configuration for {uav.uav_id}')
            n0, e0, n1, e1 = uav.region_xy
            if (n1 - n0 <= 4 or e1 - e0 <= 4
                    or not origin_n <= n0 < n1 < origin_n + 200
                    or not origin_e <= e0 < e1 < origin_e + 200
                    or self.cruise_z >= uav.spawn_ned[2] - 5):
                raise ValueError(f'Invalid region or launch position for {uav.uav_id}')
            for other in self.aircraft[:index]:
                if uav.separation(other) < self.min_separation_m:
                    raise ValueError(f'Partitions for {uav.uav_id} and {other.uav_id} are too close')

    @property
    def key(self):
        return self.mission_id, self.task_id, self.task_revision

    def validate_launch(self):
        if any(not uav.contains(uav.spawn_ned, margin=2) for uav in self.aircraft):
            raise ValueError('Every launch position must be inside its assigned partition')

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        values['aircraft'] = tuple(Aircraft(**dict(
            entry, spawn_ned=tuple(entry['spawn_ned']), region_xy=tuple(entry['region_xy'])
        )) for entry in values['aircraft'])
        for name in ('detector_labels', 'map_origin_ned'):
            if not isinstance(values[name], (list, tuple)):
                raise ValueError(f'{name} must be a sequence')
            values[name] = tuple(values[name])
        return cls(**values)


def load_fleet_assignment(profile, fleet_size=None):
    task = TaskAssignment.from_dict(profile['assignment'])
    size = fleet_size if fleet_size is not None else profile.get('default_fleet_size', len(task.aircraft))
    if type(size) is not int or not 2 <= size <= 5 or size > len(task.aircraft):
        raise ValueError('Fleet size must select 2–5 aircraft available in the profile')
    task = replace(task, aircraft=task.aircraft[:size])
    task.validate_launch()
    return task


@dataclass(frozen=True)
class TaskCancel:
    command_id: str
    task_key: tuple[str, str, int]
    reason: str
    expires_at: float


@dataclass(frozen=True)
class ExecutionDirective:
    command_id: str
    task_key: tuple[str, str, int]
    action: str
    reason: str
    expires_at: float
    observation_id: str | None = None
    uav_id: str | None = None


@dataclass(frozen=True)
class CommandAck:
    accepted: bool
    reason: str
    task_key: tuple[str, str, int] | None


@dataclass
class FleetPorts:
    """Call on the runner event loop. Persisted events supply replay beyond the live window."""

    write_event: Callable[[dict], None]
    run_id: str = field(default_factory=lambda: str(uuid4()), init=False)
    assignment: TaskAssignment | None = field(default=None, init=False)
    launch_assignment: TaskAssignment | None = field(default=None, init=False, repr=False)
    pending_revision: tuple[str, TaskAssignment] | None = field(default=None, init=False)
    review_request: ExecutionDirective | None = field(default=None, init=False)
    phase: str = field(default='idle', init=False)
    paused: bool = field(default=False, init=False)
    paused_uavs: set[str] = field(default_factory=set, init=False)
    cancelled: bool = field(default=False, init=False)
    finished: bool = field(default=False, init=False)
    finalizing: bool = field(default=False, init=False)
    artifact_index: dict = field(default_factory=dict, init=False)
    _acks: dict = field(default_factory=dict, init=False, repr=False)
    _events: deque = field(default_factory=lambda: deque(maxlen=256), init=False, repr=False)
    _sequence: int = field(default=0, init=False, repr=False)

    def emit(self, kind, **data):
        self._sequence += 1
        event = dict(data, schema_version=1, run_id=self.run_id, sequence=self._sequence, sent_at=time(),
                     monotonic_s=monotonic(), kind=kind,
                     task_key=self.assignment.key if self.assignment else None)
        self.write_event(event)
        self._events.append(event)

    def activate(self, assignment):
        ack = self.submit(f'local-{assignment.task_revision}', assignment)
        if not ack.accepted:
            raise ValueError(ack.reason)

    def submit(self, command_id, assignment):
        return self._apply('planner', command_id, assignment, TaskAssignment)

    def cancel(self, command):
        return self._apply('planner', command.command_id, command, TaskCancel)

    def directive(self, command):
        return self._apply('rsi', command.command_id, command, ExecutionDirective)

    def _apply(self, source, command_id, command, expected_type):
        key = (source, command_id)
        if key in self._acks:
            return self._acks[key]

        reason = self._reject_reason(command) if isinstance(command, expected_type) else 'invalid_command_type'
        if reason is None:
            if isinstance(command, TaskAssignment):
                if self.assignment is None:
                    self.assignment = self.launch_assignment = command
                    self.phase = 'accepted'
                else:
                    self.pending_revision = command_id, command
            elif isinstance(command, TaskCancel):
                self.cancelled = True
            elif command.action == 'request_review':
                self.review_request = command
            elif command.uav_id is None:
                self.paused = command.action == 'pause'
            elif command.action == 'pause':
                self.paused_uavs.add(command.uav_id)
            else:
                self.paused_uavs.discard(command.uav_id)
        ack = CommandAck(reason is None, reason or 'accepted', self.assignment.key if self.assignment else None)
        self._acks[key] = ack
        self.emit('command_ack', source=source, command_id=command_id, accepted=ack.accepted, reason=ack.reason,
                  requested_task_key=command.key if isinstance(command, TaskAssignment) else getattr(command, 'task_key', None))
        return ack

    def _reject_reason(self, command):
        if command.expires_at is None and not isinstance(command, TaskAssignment):
            return 'expiry_required'
        if command.expires_at is not None and (not isfinite(command.expires_at) or command.expires_at <= time()):
            return 'expired'
        if self.finished or self.finalizing or self.cancelled:
            return 'terminal_or_cancelling'
        if isinstance(command, TaskAssignment):
            if self.assignment is None:
                try:
                    command.validate_launch()
                except ValueError:
                    return 'invalid_launch_assignment'
                return None
            if command.key[:2] != self.assignment.key[:2]:
                return 'different_task'
            if command.task_revision <= self.assignment.task_revision:
                return 'stale_revision'
            if self.pending_revision:
                return 'revision_pending'
            original = self.launch_assignment
            vehicles = {(uav.uav_id, uav.vehicle_name, uav.spawn_ned) for uav in original.aircraft}
            if (command.map_origin_ned != original.map_origin_ned or command.cruise_z != original.cruise_z
                    or any((uav.uav_id, uav.vehicle_name, uav.spawn_ned) not in vehicles for uav in command.aircraft)):
                return 'requires_new_simulation'
            return None
        if self.assignment is None or command.task_key != self.assignment.key:
            return 'invalid_task_version'
        if isinstance(command, ExecutionDirective):
            if command.action not in ('pause', 'resume', 'request_review'):
                return 'unsupported_directive'
            if command.uav_id is not None and command.uav_id not in [uav.uav_id for uav in self.assignment.aircraft]:
                return 'unknown_aircraft'
            if command.action == 'request_review' and self.review_request:
                return 'review_request_pending'
        return None

    def is_paused(self, uav_id):
        return self.paused or uav_id in self.paused_uavs

    def resolve_revision(self, accepted, reason):
        command_id, requested = self.pending_revision
        if accepted:
            self.assignment = requested
        self.pending_revision = None
        self.emit('task_revision_effective' if accepted else 'task_revision_rejected', command_id=command_id,
                  requested_task_key=requested.key, reason=reason)

    def progress(self, phase, **details):
        self.phase = phase
        self.emit('task_progress', phase=phase, **details)

    def events_after(self, sequence):
        return [event.copy() for event in self._events if event['sequence'] > sequence]

    def artifacts(self):
        return self.artifact_index.copy()

    def finish(self, result):
        self.finished = True
        self.phase = result['status']
        self.emit('task_result', **result)
