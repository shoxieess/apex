"""Translate natural language into an APEX task DAG and dispatch its ready nodes."""

import argparse
from dataclasses import asdict, dataclass
import fcntl
from graphlib import CycleError, TopologicalSorter
import json
import os
from pathlib import Path
import re
from uuid import uuid4

import httpx

from uav_search.config import ROOT
from uav_search.fleet_contracts import TaskAssignment, load_fleet_assignment

SCHEMA_VERSION = 1
NODE_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}')
SYSTEM_PROMPT = """Decompose the user's natural-language mission for the supplied APEX AirSim fleet.
Use the user's language for the summary and target descriptions. Return one JSON object.
For a supported mission return {"summary": "...", "steps": [...]}.
Each step has "step_id" (short unique ASCII identifier), "uav_id" from the supplied fleet,
"action", and "depends_on" (array of prerequisite step IDs).
Supported actions and their additional fields:
- "search_area": "target_description" and "detector_labels" (1-5 plain English noun phrases,
  such as "wooden hut", with spaces instead of machine identifiers).
  Each UAV searches its own configured partition. Optional "moves" sets the minimum number
  of safe horizontal movements, default 1. Optional boolean "require_candidate" defaults to
  true. Set it to false only when the user allows the search to finish with no match.
- "verify_candidate": "candidate_from", the ID of a search_area step in its depends_on.
  Assign a different UAV than the source. The source must require a candidate.
  The reviewer inherits the target and observes the candidate from its own partition.
- "survey_area": "moves", the requested number of safe horizontal survey movements.
  Each UAV surveys its own partition and records RGB-D evidence. Use an integer between
  1 and the configured per-UAV step limit.
Use only actions listed in allowed_actions. Keep independent tasks parallel.
Preserve all ordering and platform assignments requested by the user.
Use only the supplied UAV IDs, actions and fixed partitions. Never output coordinates or motion commands.
If the mission cannot be represented with these capabilities, return {"error": "reason"}.
"""
PLAN_ACTIONS = ('search_area', 'verify_candidate', 'survey_area')


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    uav_id: str
    action: str
    depends_on: tuple[str, ...]
    target_description: str | None = None
    detector_labels: tuple[str, ...] = ()
    candidate_from: str | None = None
    moves: int | None = None
    require_candidate: bool | None = None

    def document(self):
        fields = dict(step_id=self.step_id, uav_id=self.uav_id, action=self.action, depends_on=list(self.depends_on))
        if self.action == 'search_area':
            fields.update(target_description=self.target_description, detector_labels=list(self.detector_labels))
            if self.moves is not None:
                fields['moves'] = self.moves
            if self.require_candidate is not None:
                fields['require_candidate'] = self.require_candidate
        elif self.action == 'verify_candidate':
            fields['candidate_from'] = self.candidate_from
        else:
            fields['moves'] = self.moves
        return fields


def node_id(value):
    return isinstance(value, str) and NODE_ID.fullmatch(value) is not None


def valid_text(value, limit):
    return isinstance(value, str) and len(value) <= limit and bool(value.strip())


def validate_dag(payload, fleet):
    if isinstance(payload, dict) and set(payload) == {'error'} and valid_text(payload['error'], 1200):
        raise ValueError(f"LLM could not plan this mission: {payload['error']}")
    if not isinstance(payload, dict) or set(payload) != {'summary', 'steps'} or not valid_text(payload['summary'], 1200):
        raise ValueError('Expected a task summary and a steps array')
    rows = payload['steps']
    if not isinstance(rows, list) or not 1 <= len(rows) <= 64:
        raise ValueError('Expected 1–64 task nodes')
    vehicles = {uav.uav_id for uav in fleet.aircraft}
    steps = {}
    common = {'step_id', 'uav_id', 'action', 'depends_on'}
    for row in rows:
        if not isinstance(row, dict) or not common <= row.keys():
            raise ValueError('Every task node needs step_id, uav_id, action and depends_on')
        step_id, uav_id, action, dependencies = (row[key] for key in ('step_id', 'uav_id', 'action', 'depends_on'))
        if not node_id(step_id) or step_id in steps or not isinstance(uav_id, str) or uav_id not in vehicles:
            raise ValueError('Invalid or duplicate step ID, or unknown UAV')
        if (not isinstance(dependencies, list) or not all(node_id(dep) for dep in dependencies)
                or len(set(dependencies)) != len(dependencies)):
            raise ValueError(f'Invalid dependencies for {step_id}')
        search_keys = common | {'target_description', 'detector_labels'}
        if action == 'search_area' and search_keys <= row.keys() <= search_keys | {'moves', 'require_candidate'}:
            target, labels = row['target_description'], row['detector_labels']
            if (not valid_text(target, 1000) or not isinstance(labels, list) or not 1 <= len(labels) <= 5
                    or not all(valid_text(label, 64) for label in labels)):
                raise ValueError(f'Invalid target description or detector labels for {step_id}')
            labels = tuple(' '.join(label.replace('_', ' ').split()).lower() for label in labels)
            if not all(labels):
                raise ValueError(f'Empty detector label for {step_id}')
            moves = row.get('moves')
            if 'moves' in row and (type(moves) is not int or not 1 <= moves <= fleet.max_steps_per_uav):
                raise ValueError(f'Invalid search movement count for {step_id}')
            required = row.get('require_candidate')
            if 'require_candidate' in row and type(required) is not bool:
                raise ValueError(f'Invalid candidate requirement for {step_id}')
            step = PlanStep(step_id, uav_id, action, tuple(dependencies), target.strip(), labels,
                            moves=moves, require_candidate=required)
        elif action == 'verify_candidate' and set(row) == common | {'candidate_from'}:
            source = row['candidate_from']
            if not node_id(source) or source not in dependencies:
                raise ValueError(f'{step_id} requires a direct candidate source dependency')
            step = PlanStep(step_id, uav_id, action, tuple(dependencies), candidate_from=source)
        elif action == 'survey_area' and set(row) == common | {'moves'}:
            moves = row['moves']
            if type(moves) is not int or not 1 <= moves <= fleet.max_steps_per_uav:
                raise ValueError(f'Invalid survey movement count for {step_id}')
            step = PlanStep(step_id, uav_id, action, tuple(dependencies), moves=moves)
        else:
            raise ValueError(f'Unsupported action or parameters for {step_id}')
        steps[step_id] = step
    for step in steps.values():
        if any(dependency not in steps for dependency in step.depends_on):
            raise ValueError(f'Unknown dependency for {step.step_id}')
        if step.candidate_from:
            source = steps[step.candidate_from]
            if source.action != 'search_area' or source.require_candidate is False or source.uav_id == step.uav_id:
                raise ValueError(f'{step.step_id} needs a candidate-required search by another UAV')
    try:
        order = tuple(TopologicalSorter({key: step.depends_on for key, step in steps.items()}).static_order())
    except CycleError as error:
        raise ValueError('The task graph contains a dependency cycle') from error
    return tuple(steps[key] for key in order)


def request_plan(instruction, fleet, allowed_actions=PLAN_ACTIONS):
    context = dict(instruction=instruction, coordinate_system=fleet.coordinate_system,
                   allowed_actions=allowed_actions, max_steps_per_uav=fleet.max_steps_per_uav,
                   fleet=[dict(uav_id=uav.uav_id, region_xy=uav.region_xy) for uav in fleet.aircraft])
    return request_json_plan(SYSTEM_PROMPT, context)


def request_json_plan(system_prompt, context):
    custom_url = os.getenv('APEX_PLANNER_BASE_URL')
    base_url = custom_url or os.getenv('QWEN_BASE_URL', 'https://maas.qianwenaiapi.com/compatible-mode/v1')
    api_key = os.getenv('APEX_PLANNER_API_KEY') or (None if custom_url else os.getenv('DASHSCOPE_API_KEY'))
    model = os.getenv('APEX_PLANNER_MODEL') or (None if custom_url else os.getenv('QWEN_MODEL', 'qwen3.8-flash'))
    if not api_key or not model:
        raise ValueError('Configure the planner model and API key, or use the existing Qwen configuration')
    request = dict(model=model, messages=[{'role': 'system', 'content': system_prompt},
                                          {'role': 'user', 'content': json.dumps(context, ensure_ascii=False)}],
                   response_format={'type': 'json_object'}, temperature=0, max_tokens=6000)
    if not custom_url:
        request['enable_thinking'] = False
    response = httpx.post(base_url.rstrip('/') + '/chat/completions', json=request,
                          headers={'Authorization': f'Bearer {api_key}'}, timeout=httpx.Timeout(60, connect=15))
    if response.status_code != 200:
        raise ValueError(f'Planner provider returned HTTP {response.status_code}')
    try:
        body = response.json()
        choice = body['choices'][0]
        if choice.get('finish_reason') == 'length':
            raise ValueError('Planner response was truncated')
        return json.loads(choice['message']['content']), body.get('model') or model
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('Planner provider did not return a JSON task plan') from error


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f'.{path.name}.{uuid4().hex}.tmp'
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def task_message(mission_id, step, fleet, steps, feedback):
    uav = next(uav for uav in fleet.aircraft if uav.uav_id == step.uav_id)
    search = steps[step.candidate_from] if step.candidate_from else step
    message = dict(schema_version=SCHEMA_VERSION, kind='UavTaskAssignment',
                   mission_id=mission_id, dispatch_id=f'{mission_id}:{step.step_id}', vehicle_name=uav.vehicle_name,
                   **step.document())
    message['constraints'] = dict(coordinate_system=fleet.coordinate_system, region_xy=list(uav.region_xy),
                                  cruise_z=fleet.cruise_z, min_separation_m=fleet.min_separation_m,
                                  max_steps=fleet.max_steps_per_uav, timeout_s=fleet.timeout_s)
    if step.action != 'survey_area':
        message.update(target_description=search.target_description, detector_labels=list(search.detector_labels))
    if step.candidate_from:
        message['candidate_ref'] = feedback[step.candidate_from]['artifact_ref']
    return message


def create_plan(root, instruction, fleet, *, allowed_actions=PLAN_ACTIONS):
    if not valid_text(instruction, 8000):
        raise ValueError('Enter a nonempty mission instruction of up to 8000 characters')
    if (root / 'mission_plan.json').exists():
        raise ValueError('Choose an unused output directory for the new mission')
    payload, model = request_plan(instruction, fleet, allowed_actions)
    steps = validate_dag(payload, fleet)
    if any(step.action not in allowed_actions for step in steps):
        raise ValueError('The plan includes an action outside the selected runtime capabilities')
    root.mkdir(parents=True, exist_ok=True)
    (root / 'feedback').mkdir(exist_ok=True)
    with (root / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / 'mission_plan.json').exists():
            raise ValueError('Choose an unused output directory for the new mission')
        plan = dict(schema_version=SCHEMA_VERSION, mission_id=uuid4().hex, instruction=instruction,
                    summary=payload['summary'], model=model, fleet=asdict(fleet),
                    steps=[step.document() for step in steps])
        write_json(root / 'mission_plan.json', plan)
    return plan


def validate_feedback(report, dispatch_id, uav_id, action):
    if (not isinstance(report, dict) or report.get('schema_version') != SCHEMA_VERSION
            or report.get('dispatch_id') != dispatch_id or report.get('uav_id') != uav_id
            or report.get('status') not in ('succeeded', 'failed')):
        raise ValueError(f'Invalid feedback for {dispatch_id}')
    if (report['status'] == 'succeeded' and action in ('search_area', 'survey_area')
            and not valid_text(report.get('artifact_ref'), 2048)):
        raise ValueError(f'Successful {action} feedback for {dispatch_id} requires an artifact_ref')


def record_feedback(root, uav_id, step_id, status, artifact_ref=None):
    if not node_id(uav_id) or not node_id(step_id):
        raise ValueError('Invalid UAV or step ID')
    with (root / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        task_path = root / 'dispatch' / uav_id / f'{step_id}.json'
        if not task_path.is_file():
            raise ValueError(f'No dispatched task {step_id} for UAV {uav_id}')
        task = json.loads(task_path.read_text(encoding='utf-8'))
        if task['uav_id'] != uav_id or task['step_id'] != step_id:
            raise ValueError('Dispatched task does not match its mailbox')
        report = dict(schema_version=SCHEMA_VERSION, dispatch_id=task['dispatch_id'], uav_id=uav_id,
                      status=status, artifact_ref=artifact_ref)
        validate_feedback(report, task['dispatch_id'], uav_id, task['action'])
        path = root / 'feedback' / f'{step_id}.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != report:
            raise ValueError(f'Terminal feedback for {step_id} is already recorded')
        if not path.exists():
            write_json(path, report)


def dispatch_ready(root):
    """Publish newly ready nodes once. Consumers return terminal feedback per node."""
    with (root / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = json.loads((root / 'mission_plan.json').read_text(encoding='utf-8'))
        mission_id = plan['mission_id']
        if plan.get('schema_version') != SCHEMA_VERSION or not node_id(mission_id):
            raise ValueError('Unsupported mission schema or identity')
        fleet = TaskAssignment.from_dict(plan['fleet'])
        steps = {step.step_id: step for step in validate_dag(dict(summary=plan['summary'], steps=plan['steps']), fleet)}
        paths = {key: root / 'dispatch' / step.uav_id / f'{key}.json' for key, step in steps.items()}
        sent = {key for key, path in paths.items() if path.is_file()}
        feedback = {}
        for path in sorted((root / 'feedback').glob('*.json')):
            key = path.stem
            report = json.loads(path.read_text(encoding='utf-8'))
            if key not in sent:
                raise ValueError(f'Feedback precedes dispatch for {key}')
            validate_feedback(report, f'{mission_id}:{key}', steps[key].uav_id, steps[key].action)
            feedback[key] = report
        busy = {steps[key].uav_id for key in sent - feedback.keys()}
        states, ready = {}, []
        for key, step in steps.items():
            prerequisites = [states[dependency] for dependency in step.depends_on]
            eligible = all(state == 'succeeded' for state in prerequisites)
            if key in sent:
                if not eligible or json.loads(paths[key].read_text(encoding='utf-8')) != task_message(
                        mission_id, step, fleet, steps, feedback):
                    raise ValueError(f'Published task {key} does not match its plan or prerequisite feedback')
                states[key] = feedback[key]['status'] if key in feedback else 'dispatched'
            elif any(state in ('blocked', 'failed') for state in prerequisites):
                states[key] = 'blocked'
            elif eligible and step.uav_id not in busy:
                states[key] = 'ready'
                ready.append(key)
                busy.add(step.uav_id)
            else:
                states[key] = 'waiting'
        dispatched = []
        for key in ready:
            step = steps[key]
            write_json(paths[key], task_message(mission_id, step, fleet, steps, feedback))
            states[key] = 'dispatched'
            dispatched.append(dict(step_id=key, uav_id=step.uav_id))
        status = dict(schema_version=SCHEMA_VERSION, mission_id=mission_id, states=states, newly_dispatched=dispatched)
        write_json(root / 'dispatch_status.json', status)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan_parser = commands.add_parser('plan', help='Generate a DAG and publish its first ready task nodes')
    goal = plan_parser.add_mutually_exclusive_group(required=True)
    goal.add_argument('--objective', help='High-level mission objective for capability-based planning')
    goal.add_argument('--instruction', help='Instruction for the AirSim search fleet')
    plan_parser.add_argument('--catalog', type=Path, help='Site, area and platform capability catalog for --objective')
    plan_parser.add_argument('--fleet-profile', type=Path)
    plan_parser.add_argument('--fleet-size', type=int, choices=range(2, 6))
    plan_parser.add_argument('--output', type=Path, required=True)
    dispatch_parser = commands.add_parser('dispatch', help='Read UAV feedback and publish newly ready nodes')
    dispatch_parser.add_argument('--output', type=Path, required=True)
    feedback_parser = commands.add_parser('feedback', help='Record a UAV terminal result and dispatch ready nodes')
    feedback_parser.add_argument('--output', type=Path, required=True)
    feedback_parser.add_argument('--result', type=Path, help='Structured terminal receipt for a capability mission')
    feedback_parser.add_argument('--uav-id')
    feedback_parser.add_argument('--step-id')
    feedback_parser.add_argument('--status', choices=('succeeded', 'failed'))
    feedback_parser.add_argument('--artifact-ref')
    args = parser.parse_args()
    try:
        from uav_search import mission_planner

        if args.command == 'plan':
            if args.objective is not None:
                if not args.catalog or args.fleet_profile or args.fleet_size:
                    plan_parser.error('--objective requires --catalog and uses the platforms defined there')
                plan = mission_planner.create_mission(args.output, args.objective, mission_planner.read_json(args.catalog))
            else:
                if args.catalog:
                    plan_parser.error('--catalog requires --objective')
                profile = args.fleet_profile or ROOT / 'configs/fleet_cabinlake_hut.json'
                fleet = load_fleet_assignment(json.loads(profile.read_text(encoding='utf-8')), args.fleet_size)
                plan = create_plan(args.output, args.instruction, fleet)
        else:
            plan = mission_planner.read_json(args.output / 'mission_plan.json')
        capability_mission = plan.get('kind') == mission_planner.PLAN_KIND
        if args.command == 'feedback':
            legacy = (args.uav_id, args.step_id, args.status, args.artifact_ref)
            if capability_mission:
                if not args.result or any(value is not None for value in legacy):
                    feedback_parser.error('Capability missions require only --result and --output')
                mission_planner.record_result(args.output, mission_planner.read_json(args.result))
            else:
                if args.result or not all(legacy[:3]):
                    feedback_parser.error('AirSim fleet tasks require --uav-id, --step-id and --status')
                record_feedback(args.output, *legacy)
        status = mission_planner.publish_ready(args.output) if capability_mission else dispatch_ready(args.output)
        print(json.dumps(status, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, httpx.HTTPError) as error:
        parser.exit(1, f'Global planner: {error}\n')


if __name__ == '__main__':
    main()
