"""Plan capability-based mission objectives and route their tasks to executors."""

import fcntl
from graphlib import CycleError, TopologicalSorter
import json
from math import isfinite
from time import time
from uuid import uuid4

from uav_search.global_planner import node_id, request_json_plan, valid_text, write_json

SCHEMA_VERSION = 1
PLAN_KIND = 'CapabilityMissionPlan'

# Minimum payload for each action, and its standard terminal output.
ACTIONS = {
    'navigate': (('waypoint_navigation',), 'arrival'),
    'search_target': (('wide_rgb', 'apex_search'), 'localization'),
    'capture_photo': (('waypoint_navigation', 'photo_capture'), 'photo'),
    'read_gauge': (('waypoint_navigation', 'telephoto', 'gauge_ocr'), 'reading'),
    'thermal_inspect': (('thermal_imaging',), 'thermal'),
    'report': (('report_generation',), 'report'),
}

SYSTEM_PROMPT = """Plan the mission objective as a dependency DAG for the supplied platform capabilities.
Use the objective's language in the summary and target description.
Return one JSON object: {"summary":"...", "steps":[...]} or {"error":"reason"} if the objective cannot be planned.
Each node has exactly step_id (unique short ASCII identifier), action, required_capabilities,
depends_on (list of IDs), inputs (object), outputs (list of output names from the action catalog).
Use all the action's minimum capabilities. Additional capabilities must be in the catalog.
Never output platform IDs, coordinates, or motion commands. The dispatcher assigns platforms.
A reference is {"from_step":"parent_id","output":"output_name"} and must name a direct dependency.
Action input schemas:
- navigate: {"site":"known site ID"}. Add apex_search to required_capabilities if preparing for APEX.
- search_target: {"search_area":"configured area ID","target_description":"description",
  "detector_labels":["English object phrase"]}. Only use this to localize a target of unknown position.
  If preceded by navigation to the observation viewpoint, also set "arrival" to a reference
  to that navigate node's arrival output. The same platform will do the navigation and the search.
- capture_photo: {"site":"known site ID"} or {"location": reference to a localization output}.
- read_gauge: {"site":"known site ID"} or {"location": reference to a localization output}. Covers navigating to a readable
  viewpoint, telephoto photography and reading recognition. For a search-to-reader handoff,
  set "independent_platform":true to require a reader different from the locator.
- thermal_inspect: {"site":"known equipment site ID"}. Run independently of target search unless
  the objective calls for an ordering dependency.
- report: map descriptive input names to references to the required deliverables. Depend on
  their producers. Include a report when the objective asks for multiple inspection findings.
Use only supplied site and area IDs. Respect all mission dependencies and keep independent work parallel.
"""


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def numbers(value, count):
    return (isinstance(value, list) and len(value) == count
            and all(type(v) in (float, int) and isfinite(v) for v in value))


def rectangle(value):
    return numbers(value, 4) and value[0] < value[2] and value[1] < value[3]


def contains(region, point):
    return region[0] <= point[0] <= region[2] and region[1] <= point[1] <= region[3]


def covers(region, area):
    return contains(region, area[:2]) and contains(region, area[2:])


def ids(value):
    return isinstance(value, list) and all(node_id(v) for v in value) and len(value) == len(set(value))


def validate_catalog(catalog):
    if not isinstance(catalog, dict) or set(catalog) != {
            'coordinate_system', 'sites', 'search_areas', 'platforms', 'localization_max_age_s'}:
        raise ValueError('Catalog needs a coordinate system, sites, areas, platforms and localization lifetime')
    if not node_id(catalog['coordinate_system']) or not numbers([catalog['localization_max_age_s']], 1):
        raise ValueError('Invalid coordinate system or localization lifetime')
    if catalog['localization_max_age_s'] <= 0:
        raise ValueError('Localization lifetime must be positive')
    for key, geometry in (('sites', lambda value: numbers(value, 3)), ('search_areas', rectangle)):
        if not isinstance(catalog[key], dict):
            raise ValueError(f'Invalid {key}')
        for name, entry in catalog[key].items():
            if (not node_id(name) or not isinstance(entry, dict) or set(entry) != {'description', 'geometry'}
                    or not valid_text(entry['description'], 500) or not geometry(entry['geometry'])):
                raise ValueError(f'Invalid {key} entry {name}')
    platforms = catalog['platforms']
    if not isinstance(platforms, dict) or not platforms:
        raise ValueError('Catalog requires platform entries keyed by platform ID')
    for name, platform in platforms.items():
        keys = {'capabilities', 'executors', 'region_xy', 'ready'}
        if (not node_id(name) or not isinstance(platform, dict) or set(platform) != keys
                or not ids(platform['capabilities']) or type(platform['ready']) is not bool
                or not isinstance(platform['executors'], dict) or not platform['executors']):
            raise ValueError(f'Invalid platform entry {name}')
        executors = platform['executors']
        for action, executor in executors.items():
            if (action not in ACTIONS or not node_id(executor)
                    or not set(ACTIONS[action][0]) <= set(platform['capabilities'])
                    or (action == 'search_target') != (executor == 'apex')):
                raise ValueError(f'Invalid {action} executor for {name}')
        region = platform['region_xy']
        if (region is None and set(executors) != {'report'}) or (region is not None and not rectangle(region)):
            raise ValueError(f'Invalid reachable region for {name}')


def validate_plan(payload, catalog):
    if isinstance(payload, dict) and set(payload) == {'error'} and valid_text(payload['error'], 1200):
        raise ValueError(f"LLM could not plan this objective: {payload['error']}")
    if (not isinstance(payload, dict) or set(payload) != {'summary', 'steps'}
            or not valid_text(payload['summary'], 1200) or not isinstance(payload['steps'], list)
            or not 1 <= len(payload['steps']) <= 64):
        raise ValueError('Expected a summary and 1–64 mission nodes')
    steps = {}
    keys = {'step_id', 'action', 'required_capabilities', 'depends_on', 'inputs', 'outputs'}
    for step in payload['steps']:
        if (not isinstance(step, dict) or set(step) != keys or not node_id(step['step_id'])
                or step['step_id'] in steps or not ids(step['depends_on'])
                or not isinstance(step['inputs'], dict) or not ids(step['required_capabilities'])):
            raise ValueError('Invalid mission node fields, identity, dependencies or capabilities')
        key, action = step['step_id'], step['action']
        if not node_id(action) or action not in ACTIONS:
            raise ValueError(f'Unsupported action in {key}')
        minimum, output = ACTIONS[action]
        if step['outputs'] != [output] or not set(minimum) <= set(step['required_capabilities']):
            raise ValueError(f'Invalid capabilities or declared output for {key}')
        steps[key] = step
    for step in steps.values():
        if not set(step['depends_on']) <= steps.keys():
            raise ValueError(f"Unknown prerequisite for {step['step_id']}")
        validate_inputs(step, steps, catalog)
    for step in steps.values():
        if not candidates(catalog, step, step['inputs'], steps):
            raise ValueError(f"No catalog platform supports {step['step_id']} and its configured location")
    try:
        order = TopologicalSorter({key: step['depends_on'] for key, step in steps.items()}).static_order()
        return {key: steps[key] for key in order}
    except CycleError as error:
        raise ValueError('The mission DAG contains a cycle') from error


def validate_inputs(step, steps, catalog):
    action, inputs = step['action'], step['inputs']
    keys = set(inputs)
    if action in ('navigate', 'thermal_inspect') or (action in ('capture_photo', 'read_gauge') and keys == {'site'}):
        valid = keys == {'site'} and node_id(inputs['site']) and inputs['site'] in catalog['sites']
    elif action == 'search_target':
        required = {'search_area', 'target_description', 'detector_labels'}
        labels = inputs.get('detector_labels')
        area = inputs.get('search_area')
        valid = (required <= keys <= required | {'arrival'} and node_id(area) and area in catalog['search_areas']
                 and valid_text(inputs.get('target_description'), 1000)
                 and isinstance(labels, list) and 1 <= len(labels) <= 5
                 and all(valid_text(label, 64) and label.replace('_', ' ').strip() for label in labels))
    elif action == 'read_gauge':
        valid = ({'location'} <= keys <= {'location', 'independent_platform'}
                 and type(inputs.get('independent_platform', False)) is bool)
    elif action == 'capture_photo':
        valid = keys == {'location'}
    else:
        valid = bool(inputs) and all(node_id(name) for name in inputs)
    if not valid:
        raise ValueError(f"Invalid inputs for {step['step_id']}")
    references = inputs if action == 'report' else {k: inputs[k] for k in ('arrival', 'location') if k in inputs}
    parents = set()
    for name, reference in references.items():
        if (not isinstance(reference, dict) or set(reference) != {'from_step', 'output'}
                or not node_id(reference['from_step']) or reference['from_step'] not in step['depends_on']
                or reference['output'] not in steps[reference['from_step']]['outputs']
                or action != 'report' and reference['output'] != {'arrival': 'arrival', 'location': 'localization'}[name]):
            raise ValueError(f"Invalid input reference {name} for {step['step_id']}")
        parents.add(reference['from_step'])
    if action == 'report' and parents != set(step['depends_on']):
        raise ValueError('Report inputs must reference the required deliverables')


def spatial_match(catalog, platform, inputs):
    region = platform['region_xy']
    if 'site' in inputs:
        return contains(region, catalog['sites'][inputs['site']]['geometry'])
    if 'search_area' in inputs:
        return covers(region, catalog['search_areas'][inputs['search_area']]['geometry'])
    location = inputs.get('location', {})
    return 'position' not in location or contains(region, location['position'])


def candidates(catalog, step, inputs, steps):
    # Assign an approach to an aircraft that can also fulfill the dependent APEX search.
    action = step['action']
    search_followups = [child for child in steps.values()
                        if child['action'] == 'search_target'
                        and child['inputs'].get('arrival') == {'from_step': step['step_id'], 'output': 'arrival'}]
    return [key for key, platform in catalog['platforms'].items()
            if action in platform['executors']
            and set(step['required_capabilities']) <= set(platform['capabilities'])
            and (action == 'report' or spatial_match(catalog, platform, inputs))
            and all('search_target' in platform['executors']
                    and set(child['required_capabilities']) <= set(platform['capabilities'])
                    and spatial_match(catalog, platform, child['inputs']) for child in search_followups)]


def create_mission(root, objective, catalog):
    if not valid_text(objective, 8000):
        raise ValueError('Enter a mission objective of up to 8000 characters')
    if (root / 'mission_plan.json').exists():
        raise ValueError('Choose an unused output directory for the new mission')
    validate_catalog(catalog)
    action_catalog = {action: dict(required_capabilities=capabilities, outputs=[output])
                      for action, (capabilities, output) in ACTIONS.items()}
    context = dict(objective=objective, actions=action_catalog,
                   sites={key: site['description'] for key, site in catalog['sites'].items()},
                   search_areas={key: area['description'] for key, area in catalog['search_areas'].items()},
                   platforms=[dict(capabilities=p['capabilities'], actions=list(p['executors']),
                                   reachable_sites=[key for key, site in catalog['sites'].items()
                                                    if p['region_xy'] and contains(p['region_xy'], site['geometry'])],
                                   reachable_areas=[key for key, area in catalog['search_areas'].items()
                                                    if p['region_xy'] and covers(p['region_xy'], area['geometry'])])
                              for p in catalog['platforms'].values()])
    payload, model = request_json_plan(SYSTEM_PROMPT, context)
    steps = validate_plan(payload, catalog)
    plan = dict(kind=PLAN_KIND, schema_version=SCHEMA_VERSION, mission_id=uuid4().hex, objective=objective,
                summary=payload['summary'], model=model, catalog=catalog, steps=list(steps.values()))
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (root / 'mission_plan.json').exists():
            raise ValueError('Choose an unused output directory for the new mission')
        write_json(root / 'mission_plan.json', plan)
    return plan


def validate_result(task, result, now):
    if (not isinstance(result, dict) or any(result.get(field) != task[field]
            for field in ('schema_version', 'dispatch_id', 'step_id', 'platform_id'))
            or result.get('status') not in ('succeeded', 'failed') or not isinstance(result.get('outputs'), dict)):
        raise ValueError(f"Invalid result identity or state for {task['dispatch_id']}")
    outputs = result['outputs']
    if result['status'] == 'failed':
        if outputs or not valid_text(result.get('reason'), 2048):
            raise ValueError('Failed execution needs a reason and no successful outputs')
        return
    output, = task['outputs']
    if set(outputs) != {output} or not isinstance(outputs[output], dict):
        raise ValueError(f'Terminal success needs the declared {output} output')
    data = outputs[output]
    evidence = valid_text(data.get('evidence_ref'), 2048)
    geometry = numbers(data.get('position'), 3) and data.get('coordinate_system') == task['coordinate_system']
    if output == 'arrival':
        valid = geometry and data.get('site_id') == task['inputs']['site']['id']
    elif output == 'localization':
        observed = data.get('observed_at')
        valid = (geometry and evidence and numbers([observed], 1) and 0 < observed <= now
                 and contains(task['inputs']['search_area']['region_xy'], data['position']))
    elif output == 'reading':
        valid = evidence and numbers([data.get('value')], 1) and valid_text(data.get('unit'), 64)
    elif output == 'thermal':
        valid = evidence and isinstance(data.get('anomalies'), list)
    else:
        valid = evidence
    if not valid:
        raise ValueError(f"Invalid {output} output for {task['dispatch_id']}")


def record_result(root, result):
    if not isinstance(result, dict) or not all(node_id(result.get(k)) for k in ('step_id', 'platform_id')):
        raise ValueError('Result requires valid step and platform IDs')
    step_id = result['step_id']
    with (root / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        task_path = root / 'dispatch' / result['platform_id'] / f'{step_id}.json'
        if not task_path.is_file():
            raise ValueError(f'No dispatch for {step_id} and that platform')
        validate_result(read_json(task_path), result, time())
        path = root / 'feedback' / f'{step_id}.json'
        if path.exists():
            if read_json(path) != result:
                raise ValueError(f'Terminal feedback for {step_id} is already recorded')
        else:
            write_json(path, result)


def resolve_inputs(step, catalog, results):
    inputs = dict(step['inputs'])
    # Dereference delivered outputs. APEX needs the area and target, with arrival enforced by the scheduler.
    for name, value in step['inputs'].items():
        if isinstance(value, dict):
            inputs[name] = results[value['from_step']]['outputs'][value['output']]
    if 'site' in inputs and step['action'] != 'report':
        key = inputs['site']
        inputs['site'] = dict(id=key, position=catalog['sites'][key]['geometry'])
    if step['action'] == 'search_target':
        key = inputs['search_area']
        inputs['search_area'] = dict(id=key, region_xy=catalog['search_areas'][key]['geometry'])
        inputs.pop('arrival', None)
    if step['action'] in ('capture_photo', 'read_gauge') and 'location' in inputs:
        inputs['location'] = dict(inputs['location'], valid_until=(
            inputs['location']['observed_at'] + catalog['localization_max_age_s']))
    if step['action'] == 'read_gauge':
        inputs.pop('independent_platform', None)
    return inputs


def publish_ready(root):
    """Match eligible nodes to idle platforms and persist their assignments once."""
    with (root / '.dispatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read_json(root / 'mission_plan.json')
        if plan['kind'] != PLAN_KIND or plan['schema_version'] != SCHEMA_VERSION or not node_id(plan['mission_id']):
            raise ValueError('Unsupported capability mission identity or schema')
        catalog, mission_id = plan['catalog'], plan['mission_id']
        validate_catalog(catalog)
        steps = validate_plan({key: plan[key] for key in ('summary', 'steps')}, catalog)
        status_path = root / 'platform_status.json'
        ready = read_json(status_path) if status_path.exists() else {}
        if (not isinstance(ready, dict) or not ready.keys() <= catalog['platforms'].keys()
                or any(type(value) is not bool for value in ready.values())):
            raise ValueError('Platform status must map known platform IDs to readiness booleans')

        sent, results, now = {}, {}, time()
        for path in (root / 'dispatch').glob('*/*.json'):
            task = read_json(path)
            key, platform = path.stem, path.parent.name
            if (key in sent or key not in steps or platform not in catalog['platforms']
                    or task['step_id'] != key or task['platform_id'] != platform
                    or task['dispatch_id'] != f'{mission_id}:{key}' or task['action'] != steps[key]['action']):
                raise ValueError(f'Dispatch identity mismatch for {path}')
            sent[key] = task
        for path in (root / 'feedback').glob('*.json'):
            if path.stem not in sent:
                raise ValueError(f'Feedback precedes dispatch for {path.stem}')
            result = read_json(path)
            validate_result(sent[path.stem], result, now)
            results[path.stem] = result

        busy = {sent[key]['platform_id'] for key in sent.keys() - results.keys()}
        states, reasons, dispatched = {}, {}, []
        for key, step in steps.items():
            parents = [states[parent] for parent in step['depends_on']]
            if key in sent:
                states[key] = results[key]['status'] if key in results else 'dispatched'
                continue
            if any(state in ('failed', 'blocked') for state in parents):
                states[key], reasons[key] = 'blocked', 'prerequisite_unsatisfied'
                continue
            if any(state != 'succeeded' for state in parents):
                states[key], reasons[key] = 'waiting', 'awaiting_prerequisite_receipt'
                continue
            inputs = resolve_inputs(step, catalog, results)
            location = inputs.get('location') if step['action'] in ('capture_photo', 'read_gauge') else None
            if location and location['valid_until'] <= time():
                states[key], reasons[key] = 'blocked', 'localization_expired'
                continue
            # Keep catalog IDs for static geometry, while testing the actual position of dynamic targets.
            match_inputs = dict(step['inputs'], location=location) if location else step['inputs']
            eligible = candidates(catalog, step, match_inputs, steps)
            if 'arrival' in step['inputs'] and step['action'] == 'search_target':
                arrival_step = step['inputs']['arrival']['from_step']
                arrival_position = results[arrival_step]['outputs']['arrival']['position']
                if not contains(inputs['search_area']['region_xy'], arrival_position):
                    states[key], reasons[key] = 'blocked', 'arrival_outside_search_area'
                    continue
                source = sent[arrival_step]['platform_id']
                eligible = [platform for platform in eligible if platform == source]
            if step['action'] == 'read_gauge' and step['inputs'].get('independent_platform'):
                source = sent[step['inputs']['location']['from_step']]['platform_id']
                eligible = [platform for platform in eligible if platform != source]
            if not eligible:
                states[key], reasons[key] = 'blocked', 'no_capable_reachable_platform'
                continue
            platform_id = next((platform for platform in eligible
                                if platform not in busy and ready.get(platform, catalog['platforms'][platform]['ready'])), None)
            if platform_id is None:
                states[key], reasons[key] = 'waiting', 'awaiting_available_platform'
                continue
            executor = catalog['platforms'][platform_id]['executors'][step['action']]
            task = dict(schema_version=SCHEMA_VERSION, mission_id=mission_id, dispatch_id=f'{mission_id}:{key}',
                        step_id=key, action=step['action'], platform_id=platform_id, executor=executor,
                        coordinate_system=catalog['coordinate_system'], inputs=inputs, outputs=step['outputs'])
            write_json(root / 'dispatch' / platform_id / f'{key}.json', task)
            states[key] = 'dispatched'
            busy.add(platform_id)
            dispatched.append(dict(step_id=key, platform_id=platform_id, executor=executor))
        status = dict(schema_version=SCHEMA_VERSION, mission_id=mission_id, states=states, reasons=reasons,
                      newly_dispatched=dispatched)
        write_json(root / 'dispatch_status.json', status)
        return status
