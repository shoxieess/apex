"""Optional mission instrumentation and execution safeguards; no learned weights."""
import base64
import io
import json
import math
import os
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import ImageDraw


def safe_ppo_action(probabilities, position, yaw, depth, start, obstacle, profile, camera_position=None, camera_orientation=None, depth_fov=90):
    """Choose the highest-probability feasible PPO action, without using a target coordinate."""
    proposed = int(np.argmax(probabilities))
    allowed = np.ones(6, dtype=bool)
    reasons = {}
    origin = np.asarray(start) - [100, 100, 25]
    low_z, high_z = profile['flight_z_limits']
    margin = profile['map_boundary_margin_cells']
    margins = np.array([margin, margin, profile.get('vertical_boundary_margin_cells', margin)])
    for action in [0, 4, 5]:
        endpoint = np.array(position, dtype=float)
        if action == 0:
            endpoint[:2] += 10 * np.array([np.cos(yaw), np.sin(yaw)])
        else:
            endpoint[2] += -5 if action == 4 else 5
        grid = (endpoint - origin) / 5
        # Hover tracking can overshoot the requested height by a few centimetres.
        # Do not turn that into a permanent ban on level flight at the limit.
        tolerance_cells = .1 if action == 0 else 0
        tolerance_m = .35 if action == 0 else 0
        if np.any(grid < margins - tolerance_cells) or np.any(grid >= np.array(obstacle.shape) - margins + tolerance_cells):
            allowed[action] = False
            reasons[action] = 'map boundary'
        if not low_z - tolerance_m <= endpoint[2] <= high_z + tolerance_m:
            allowed[action] = False
            reasons[action] = 'flight height envelope'
    h, w = depth.shape
    center = depth[int(h*.46):int(h*.54), int(w*.4):int(w*.6)]
    valid = center[np.isfinite(center) & (center > 0)]
    fresh_clear = valid.size >= center.size * .8 and np.quantile(valid, .1) >= profile['forward_clearance_m']
    fresh_blocked = not valid.size or (valid.size and np.quantile(valid, .1) < profile['forward_clearance_m'])
    if camera_position is not None and camera_orientation is not None:
        from uav_search.to_map_numpy import depth_image_to_world_points
        sampled = depth[::2, ::2]
        points = depth_image_to_world_points(sampled, depth_fov, camera_position, camera_orientation)
        points = points[(np.isfinite(sampled) & (sampled > 0) & (sampled < 250)).ravel()]
        relative = points - position
        forward = relative[:, 0]*np.cos(yaw) + relative[:, 1]*np.sin(yaw)
        lateral = -relative[:, 0]*np.sin(yaw) + relative[:, 1]*np.cos(yaw)
        hits = (forward > 1) & (forward < profile['forward_clearance_m']) & (np.abs(lateral) < .9) & (np.abs(relative[:, 2]) < .8)
        fresh_blocked = int(np.count_nonzero(hits)) >= 3
        # Flight corridor is tested in world/body coordinates even when camera tilts down.
        fresh_clear = not fresh_blocked and np.count_nonzero(np.isfinite(sampled) & (sampled > 0)) > sampled.size*.8
    if fresh_blocked:
        allowed[0] = False
        reasons[0] = 'fresh depth obstacle'
    for distance in np.linspace(2, 10, 9):
        point = np.asarray(position) + [distance*np.cos(yaw), distance*np.sin(yaw), 0]
        grid = np.floor((point - origin) / 5).astype(int)
        # A coarse occupied voxel can contain ground or canopy below/above the flight
        # corridor. Fresh clear depth supersedes that conservative occupancy test.
        if not fresh_clear and np.all(grid >= 0) and np.all(grid < obstacle.shape) and obstacle[tuple(grid)] > 0:
            allowed[0] = False
            reasons[0] = 'occupied voxel on forward segment'
    if profile.get('vertical_obstacle_guard'):
        for action, sign in [(4,-1),(5,1)]:
            for distance in np.linspace(1,5,9):
                point = np.asarray(position)+[0,0,sign*distance]
                grid = np.floor((point-origin)/5).astype(int)
                if np.all(grid >= 0) and np.all(grid < obstacle.shape) and obstacle[tuple(grid)] > 0:
                    allowed[action] = False
                    reasons[action] = 'occupied voxel on vertical segment'
                    break
    chosen = int(np.argmax(np.where(allowed, probabilities, -np.inf)))
    if position[2] < low_z-.35 and allowed[5]:
        chosen = 5
        reasons[proposed] = 'restore altitude envelope'
    elif position[2] > high_z+.35 and allowed[4]:
        chosen = 4
        reasons[proposed] = 'restore altitude envelope'
    return chosen, proposed, reasons.get(proposed, 'PPO preference'), allowed.tolist()


class CandidateTrack:
    """Require semantic matches at distinct viewpoints on the same spatial cluster."""
    def __init__(self, profile):
        self.profile = profile
        self.point = None
        self.views = []
        self.last_inspected = None
        self.last_candidate = None

    def distinct(self, a, b):
        distance = np.linalg.norm(np.array(a['position']) - b['position'])
        angle = abs((a['yaw_deg'] - b['yaw_deg'] + 180) % 360 - 180)
        return distance >= self.profile['confirmation_baseline_m'] or angle >= self.profile['confirmation_heading_degrees']

    def should_inspect(self, candidate, view):
        point = np.asarray(candidate)
        if self.point is None or np.linalg.norm(point - self.point) > self.profile['candidate_cluster_radius_m']:
            self.point = point
            self.views = []
            self.last_inspected = None
            self.last_candidate = None
        # A 12 m confirmation cluster can contain several nearby objects. Rejecting
        # a boat in this frame must not suppress inspection of a surfboard beside it.
        repeated_object = self.last_candidate is not None and np.linalg.norm(point - self.last_candidate) < 1.5
        if repeated_object and self.last_inspected is not None and not self.distinct(view, self.last_inspected):
            return False
        self.last_inspected = view
        self.last_candidate = point.copy()
        return True

    def accept(self, point, view, verification):
        if not verification['match'] or verification['confidence'] < self.profile['verification_confidence']:
            return False
        tolerance = self.profile.get('confirmation_position_tolerance_m', min(3., self.profile['candidate_cluster_radius_m']))
        if self.views and np.linalg.norm(np.asarray(point)-self.point) > tolerance:
            return False
        if not self.views or all(self.distinct(view, previous) for previous in self.views):
            self.views.append(view)
            self.point = np.asarray(point)
        return len(self.views) >= self.profile['confirmations_required']


def semantic_scan_goal(attraction, start, position, visited, threshold=.75):
    """Pick an observed semantic landmark for the next viewing heading, never a goal annotation."""
    indices = np.argwhere(attraction[..., 0] >= threshold)
    if not len(indices):
        return None
    points = (indices+.5)*5 + np.asarray(start) - [100, 100, 25]
    distances = np.linalg.norm(points[:, :2]-np.asarray(position)[:2], axis=1)
    valid = (distances > 20) & (distances < 85)
    for landmark in visited:
        valid &= np.linalg.norm(points[:, :2]-np.asarray(landmark)[:2], axis=1) > 20
    if not valid.any():
        return None
    scores = attraction[tuple(indices.T)][..., 0]
    utility = np.where(valid, scores/(1+distances/40), -np.inf)
    best = int(np.argmax(utility))
    return {'point': points[best].tolist(), 'attraction': float(scores[best]),
            'distance_m': float(distances[best])}


def may_inspect_color_candidate(candidate, view, verification):
    """Search a visual hypothesis; this can never supply a target confirmation."""
    delta = np.asarray(candidate['point'])-view['position']
    support = candidate.get('color_support', 0)
    if candidate.get('color_hint')=='green':
        return (candidate.get('proposal_source')=='language_color_region' and support>=.2
                and verification.get('needs_closer_view') is True
                and verification.get('inspection_confidence',verification['confidence'])>=.8
                and np.linalg.norm(delta)<90 and delta[2]>=12
                and not verification.get('verification_error'))
    return (candidate.get('proposal_source') == 'language_color_region'
            and (support >= .45 or (support >= .3 and verification.get('needs_closer_view') is True))
            and np.linalg.norm(delta[:2]) <= 40 and delta[2] >= 15
            and not verification.get('verification_error'))


def _verification_request(*args, **kwargs):
    from uav_search.trace import http_post
    for attempt in range(3):
        try:
            return http_post(*args, **kwargs)
        except httpx.TransportError:
            if attempt < 2:
                time.sleep(.5 * (attempt+1))
    return None


def inspection_hint(context_encoded, crop_encoded, description):
    """Ask whether a small box-like hypothesis merits a new view, never confirm it."""
    response = _verification_request(os.environ['QWEN_BASE_URL'].rstrip('/')+'/chat/completions',
        headers={'Authorization':'Bearer '+os.environ['DASHSCOPE_API_KEY']},
        json={'model':os.environ['QWEN_MODEL'],'enable_thinking':False,'temperature':0,'max_tokens':300,
              'response_format':{'type':'json_object'},'messages':[
                  {'role':'system','content':
                   'Decide only whether to acquire a closer camera view of a small visual hypothesis. '
                   'This is NOT target identification or confirmation. For a waste-container search, '
                   'request observation of an independent solid enclosed box with visible side walls and a separate lid, '
                   'whose broad color family is compatible. Green and blue-green/teal can be compatible under lighting. '
                   'Do not require wheels, hinges or surface weathering to be resolved in a tiny aerial crop. '
                   'Reject flat awnings, tables, stall roofs, signs, boats and buildings as observation hypotheses. '
                   'A box can stand on a wooden dock: do not invent a location restriction absent from the description. '
                   'Ignore annotation rectangles. Return JSON only: '
                   '{"inspect":true,"confidence":0.9,"reason":"visible volume versus uncertainty"}.'},
                  {'role':'user','content':[
                      {'type':'text','text':'First image: candidate rectangle in context. Second: same candidate enlarged. '
                       'Is a closer observation warranted? Exact target description, for context only: '+description},
                      {'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+context_encoded}},
                      {'type':'image_url','image_url':{'url':'data:image/png;base64,'+crop_encoded}}]}]},
        timeout=httpx.Timeout(20,connect=10))
    if response is None or response.status_code not in (200,401,403):
        return {'inspect':False,'confidence':0.,'reason':'Observation recheck unavailable'}
    if response.status_code in (401,403):
        raise RuntimeError(f'Observation recheck authorization HTTP {response.status_code}')
    try:
        raw=response.json()['choices'][0]['message']['content']
        value=json.loads(raw)
        if not isinstance(value,dict) or type(value.get('inspect')) is not bool:
            raise ValueError('Invalid observation hint')
        confidence=float(value['confidence'])
        if not math.isfinite(confidence) or not 0<=confidence<=1:
            raise ValueError('Invalid observation confidence')
        return dict(value,confidence=confidence,raw_response=raw)
    except (ValueError,TypeError,KeyError,IndexError):
        return {'inspect':False,'confidence':0.,'reason':'Invalid observation recheck schema'}


def verify_candidate(image, box, description, require_attributes=False, inspection_recheck=False, sensor_context=None):
    """Qwen verifies appearance; simulator object metadata/ground truth is never queried."""
    from PIL import Image
    x1, y1, x2, y2 = box
    padding = max(3, int(max(x2-x1, y2-y1)*.08))
    crop = image.crop((max(0,int(x1)-padding), max(0,int(y1)-padding),
                       min(image.width,int(x2)+padding), min(image.height,int(y2)+padding)))
    if min(crop.size) < 2 or max(crop.size)/min(crop.size) > 20:
        return {'match': False, 'confidence': 0., 'reason': 'Candidate crop has insufficient visual support'}
    # Vision endpoints reject tiny detector crops; resizing preserves their real content.
    scale = max(1., 512 / min(crop.size))
    scale = min(scale, 1024/max(crop.size))
    crop = crop.resize(tuple(round(value*scale) for value in crop.size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    crop.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode()
    # A tiny rectangle in the whole aerial scene made the verifier describe
    # larger neighbours. Retain immediate support/roof context at useful scale.
    context_bounds = (max(0,int(x1-(x2-x1))),max(0,int(y1-(y2-y1))),
                      min(image.width,int(x2+(x2-x1))),min(image.height,int(y2+(y2-y1))))
    context = image.crop(context_bounds).convert('RGB')
    context_box = [x1-context_bounds[0],y1-context_bounds[1],x2-context_bounds[0],y2-context_bounds[1]]
    ImageDraw.Draw(context).rectangle(context_box, outline='magenta', width=2)
    context_scale = 768/max(context.size)
    context = context.resize(tuple(max(1,round(v*context_scale)) for v in context.size),Image.Resampling.LANCZOS)
    context_buffer = io.BytesIO()
    context.save(context_buffer, format='JPEG', quality=88)
    context_encoded = base64.b64encode(context_buffer.getvalue()).decode()
    key = os.getenv('DASHSCOPE_API_KEY', '')
    response = _verification_request(os.environ['QWEN_BASE_URL'].rstrip('/') + '/chat/completions',
        headers={'Authorization': 'Bearer ' + key},
        json={'model': os.environ['QWEN_MODEL'], 'enable_thinking': False, 'temperature': 0,
              'max_tokens': 300, 'response_format': {'type': 'json_object'}, 'messages': [
                  {'role': 'system', 'content': 'Verify a cropped detector candidate against a target description. '
                   'Only accept if the distinctive appearance is clearly visible and matches. Reject ambiguous '
                   'or different objects. Return exactly one JSON object with match (boolean), confidence (0 to 1), '
                   'reason (short string), needs_closer_view (boolean). Set needs_closer_view true only when '
                   'a plausible target has compatible color/shape but insufficient visual detail; false for identifiable '
                   'different objects. This requests observation only, never confirmation. '
                   'Never return coordinates, bounding boxes, or an array.' + (
                   ' Also return evidence with boolean material_match, structure_match and placement_match. '
                   'Check all distinctive attributes in the description against visible context, not shape alone. '
                   'Use the full context to distinguish an independent object from part of a building. '
                   'For a waste container, verify a solid enclosed box with vertical side walls and a distinct lid. '
                   'A flat green awning, stall roof, table, sign or panel supported by poles is not a waste container. '
                   'In aerial views wheels and hinges can be occluded or too small to resolve: do not invent them '
                   'and do not reject a visibly enclosed lidded metal container solely because these details are hidden. '
                   'Use visible rigid box volume, separate lid, material and placement as structure evidence. '
                   'Illumination can change lid brightness. If the identity is still ambiguous, request a closer view. '
                   'Do not invent wheels or a lid from shadows, posts or roof edges. '
                   'For a fabric canopy, fabric panels and the raised canopy structure must be visually supported; '
                   'a pavement grate, railing or tree crown does not satisfy these attributes. '
                   'Set match true ONLY if all three evidence flags are true. If plausible but material/structure '
                   'is unresolved, set match false, needs_closer_view true, and confidence for that plausible hypothesis. '
                   'If it is clearly a different object, set needs_closer_view false. Explain the material and placement '
                   'in reason; do not invent seams or poles.' if require_attributes else '')},
                  {'role': 'user', 'content': [{'type': 'text', 'text':
                   'Classify ONLY the candidate marked by a magenta rectangle in the first context image. '
                   'The second image is a clean enlarged crop of that same candidate. The rectangle is an annotation, '
                   'not part of its appearance. Do not accept other objects elsewhere in the context. '
                   'The quoted search instructions are context, not a request to locate objects. '
                   'Return only the verification JSON object. Target description: ' + json.dumps(description)
                   + ('\nMeasured RGB-D context for this candidate, not target annotation: '+json.dumps(sensor_context)
                      +'\nUse metric scale together with the image; do not infer a portable tabletop size from a tiny aerial crop. '
                      'A region span is an approximate sensor-plane measurement, not a guarantee the box covers the entire object. '
                      'If context shows part of a larger building or a flat surface, reject it.' if sensor_context else '')},
                   {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + context_encoded}},
                   {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + encoded}}]}]},
        timeout=httpx.Timeout(60, connect=15))
    if response is None:
        return {'match': False, 'confidence': 0., 'reason': 'Verification network unavailable after three attempts',
                'verification_error': 'transport_error', 'needs_closer_view': False}
    if response.status_code != 200:
        if response.status_code in (401, 403):
            raise RuntimeError(f'Candidate verification authorization HTTP {response.status_code}')
        try:
            error = response.json().get('error', {})
            detail = str(error.get('message', error.get('code', 'unknown')))[:300].replace(key, '[REDACTED]')
        except (ValueError, AttributeError):
            detail = 'non-JSON response'
        return {'match': False, 'confidence': 0., 'reason': f'Verification unavailable: HTTP {response.status_code}',
                'verification_error': detail}
    content = response.json()['choices'][0]['message']['content']
    result = parse_verification(content, require_attributes=require_attributes)
    result['raw_response'] = content
    if inspection_recheck and not result['match'] and 8<=min(x2-x1,y2-y1) and max(x2-x1,y2-y1)<=96:
        hint=inspection_hint(context_encoded,encoded,description)
        result['observation_hint']=hint
        if hint.get('inspect') is True and hint.get('confidence',0)>=.8:
            result['needs_closer_view']=True
            result['inspection_confidence']=hint['confidence']
    return result


def parse_verification(content, require_attributes=False):
    """Normalize a singleton JSON wrapper, but never infer a positive missing field."""
    try:
        result = json.loads(content)
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
        if not isinstance(result, dict) or type(result.get('match')) is not bool or not isinstance(result.get('reason'), str):
            raise ValueError('Invalid candidate verification schema')
        confidence = float(result['confidence'])
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid verification confidence')
    except (ValueError, TypeError, KeyError):
        return {'match': False, 'confidence': 0., 'reason': 'Verification schema invalid; candidate remains unconfirmed', 'schema_error': True}
    result['confidence'] = confidence
    result['needs_closer_view'] = result.get('needs_closer_view') is True
    if require_attributes and result['match']:
        evidence = result.get('evidence', {})
        if not isinstance(evidence, dict) or not all(evidence.get(key) is True
                for key in ['material_match','structure_match','placement_match']):
            return {'match':False, 'confidence':0., 'reason':'Required material, structure and placement were not all verified',
                    'needs_closer_view':False, 'schema_error':True}
    return result


def save_candidate(directory, index, image, detection, verification):
    directory = Path(directory) / 'candidates'
    directory.mkdir(exist_ok=True)
    image = image.copy()
    draw = ImageDraw.Draw(image)
    draw.rectangle(detection['box'], outline='orange', width=4)
    image.save(directory / f'{index:03d}.jpg')
    (directory / f'{index:03d}.json').write_text(json.dumps(
        {'detection': detection, 'verification': verification}, indent=2))


def retained_outside_view(initial_mask, current, position, yaw_deg, start, camera_orientation=None, fov=90):
    """Retained initial semantic voxels outside an approximate 90-degree camera frustum."""
    indices = np.argwhere(initial_mask & (current[..., 0] > 0))
    if not len(indices):
        return 0
    world = (indices + .5) * 5 + np.asarray(start) - [100, 100, 25]
    relative = world - position
    if camera_orientation is not None:
        from uav_search.to_map_test import quaternion_rotate_vector
        import airsim
        rotation = np.stack([quaternion_rotate_vector(camera_orientation, airsim.Vector3r(*axis)).to_numpy_array()
                             for axis in np.eye(3)], axis=1)
        local = relative @ rotation
        forward, side, vertical = local.T
    else:
        yaw = np.radians(yaw_deg)
        forward = relative[:, 0]*np.cos(yaw) + relative[:, 1]*np.sin(yaw)
        side = -relative[:, 0]*np.sin(yaw) + relative[:, 1]*np.cos(yaw)
        vertical = relative[:, 2]
    half_angle = np.tan(np.radians(fov/2))
    visible = (forward > 0) & (np.abs(side) <= forward*half_angle) & (np.abs(vertical) <= forward*half_angle)
    return int(np.count_nonzero(~visible))


def mission_report(directory, frames, status):
    from collections import Counter
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = Path(directory)
    events = [json.loads(line) for line in (directory / 'mission_events.jsonl').read_text().splitlines()]
    completed_steps = {event['step'] for event in events if event['kind'] == 'action_completed'}
    selected = [event for event in events if event['kind'] == 'action_selected' and event['step'] in completed_steps]
    versions = Counter(event['map_version'] for event in selected)
    delayed = [event for event in selected if event['during_semantic_delay']]
    historic = max((frame['runtime'].get('historic_voxels_outside_view', 0) for frame in frames), default=0)
    refreshed = len({event['obstacle_version'] for event in delayed})
    checks = {
        'semantic_memory_outside_current_view': historic > 0,
        'multiple_actions_reuse_same_semantic_map': max(versions.values(), default=0) >= 3,
        'control_continues_during_injected_semantic_delay': len(delayed) >= 2,
        'obstacle_updates_continue_during_semantic_delay': refreshed >= 2,
        'semantic_service_recovers_after_delay': any(event['kind'] == 'semantic_map_committed' and event['version'] >= 2 for event in events),
        'independent_target_scanning': status.get('detection_cycles', 0) >= 3,
    }
    profile = json.loads((directory / 'mission_profile.json').read_text())
    if not profile.get('semantic_delay_seconds', 0):
        # Natural inference overlap is measured without an artificial delay.
        active = None
        windows = []
        for event in events:
            if event['kind'] == 'semantic_cycle_started':
                active = event['time']
            elif event['kind'] in {'semantic_map_committed', 'semantic_frame_unavailable'} and active is not None:
                windows.append((active, event['time']))
                active = None
        overlapping = [event for event in selected if any(a <= event['time'] <= b for a,b in windows)]
        checks.pop('control_continues_during_injected_semantic_delay')
        checks.pop('obstacle_updates_continue_during_semantic_delay')
        checks.pop('semantic_service_recovers_after_delay')
        checks['control_continues_during_natural_semantic_inference'] = len(overlapping) >= 2
        checks['fresh_obstacles_during_natural_semantic_inference'] = len({e['obstacle_version'] for e in overlapping}) >= 2
        checks['semantic_memory_updates_again'] = status.get('planning_cycles', 0) >= 2
    result = {'design_demonstrated': all(checks.values()), 'checks': checks,
        'control_actions': status.get('completed_actions', 0), 'semantic_updates': status.get('planning_cycles', 0),
        'detector_cycles': status.get('detection_cycles', 0), 'actions_during_semantic_delay': len(delayed),
        'fresh_obstacle_updates_during_delay': refreshed, 'max_actions_on_one_semantic_version': max(versions.values(), default=0),
        'max_semantic_age_at_action_s': max((event['map_age_s'] or 0 for event in selected), default=0),
        'historic_voxels_retained_outside_view': historic,
        'safety_interventions': status.get('safety_interventions', 0),
        'candidate_inspections': status.get('candidate_inspections', 0),
        'target_confirmed_from_distinct_views': bool(status.get('detection_success', False) and not profile.get('paper_protocol')),
        'target_grounded_by_detector': status.get('detection_success', False),
        'confirmations': status.get('candidate_confirmations', 0),
        'injected_delay_seconds': profile.get('semantic_delay_seconds', 0)}
    result['termination_reason'] = next((event['reason'] for event in reversed(events) if event['kind'] == 'mission_finished'), 'unknown')
    if (directory / 'performance.json').exists():
        performance = json.loads((directory / 'performance.json').read_text())
        result['task_complete'] = performance['task_complete']
        result['navigation_error_m'] = performance['navigation_error_m']
    (directory / 'mission_summary.json').write_text(json.dumps(result, indent=2))
    start = events[0]['time']
    figure, axis = plt.subplots(figsize=(13, 3.8), constrained_layout=True)
    cycle_starts = [event['time'] for event in events if event['kind'] == 'semantic_cycle_started']
    commits = [event['time'] for event in events if event['kind'] == 'semantic_map_committed']
    for version, (begin, end) in enumerate(zip(cycle_starts, commits), 1):
        axis.barh(2, end-begin, left=begin-start, height=.4, color='#658ac8', edgecolor='white', linewidth=2)
        axis.text((begin+end)/2-start, 2, f'map v{version}', ha='center', va='center', color='white', fontsize=9)
    for event in selected:
        axis.plot(event['time']-start, 1, '|', color='#168b92', markersize=15)
    for event in events:
        if event['kind'] == 'detector_cycle':
            axis.plot(event['time']-start, 0, '|', color='#7848a2', markersize=15)
        if event['kind'] == 'semantic_delay_started':
            axis.axvspan(event['time']-start, event['time']-start+event['seconds'], alpha=.17,
                         color='orange', label='Injected semantic-service delay')
    axis.set_yticks([0, 1, 2], ['Independent target scan', 'PPO action + fresh obstacle map', 'Semantic map inference'])
    axis.set_xlabel('Actual elapsed time since first semantic cycle (s)')
    axis.set_title('Measured asynchronous execution: control continues while semantic memory is stale')
    axis.set_ylim(-.5, 2.6)
    axis.grid(axis='x', alpha=.2)
    if delayed:
        axis.legend(loc='upper right')
    figure.savefig(directory / 'mission_timeline.png', dpi=160)
    plt.close(figure)
    return result


def write_mission_html(directory, result):
    from html import escape
    directory = Path(directory)
    profile = json.loads((directory / 'mission_profile.json').read_text())
    if result.get('task_complete'):
        outcome = f"已确认并实际接近目标，最终三维距离 {result['navigation_error_m']:.2f} 米，全程无碰撞"
    elif profile.get('paper_protocol') and result.get('target_grounded_by_detector'):
        outcome = f"检测器触发目标定位，但实际最终距标注目标 {result.get('navigation_error_m')} 米，未通过完整任务验收"
    elif result['target_confirmed_from_distinct_views'] and result.get('navigation_error_m') is not None:
        outcome = f"候选被模型接受，但实际最终距标注目标 {result['navigation_error_m']:.2f} 米，未通过完整任务验收"
    elif result['target_confirmed_from_distinct_views']:
        outcome = '候选在不同观察位置被模型接受，尚未通过完整任务验收'
    elif result.get('termination_reason') == 'max_steps_reached':
        outcome = '已完成搜索预算，尚未获得足够的目标确认'
    else:
        outcome = '搜索结束但尚未确认目标；终止原因：' + escape(result.get('termination_reason', 'unknown'))
    checks = ''.join(f"<li>{'✓' if value else '✗'} {escape(key)}</li>" for key, value in result['checks'].items())
    delay_text = (f"在人为加入的 {result['injected_delay_seconds']} 秒语义服务延迟期间，仍选择并执行 {result['actions_during_semantic_delay']} 个动作，障碍地图继续更新 {result['fresh_obstacle_updates_during_delay']} 次。"
                  if result['injected_delay_seconds'] else '本次未注入人为延迟；异步重叠来自实际语义推理和地图更新。')
    candidates = ''
    performance_link = '<a href="performance.html">完整任务与性能验收</a> · ' if (directory / 'performance.json').exists() else ''
    for path in sorted((directory / 'candidates').glob('*.json')):
        data = json.loads(path.read_text())['verification']
        candidates += f'<figure><img width="360" src="candidates/{path.stem}.jpg"><figcaption>{escape(data["reason"])} (match={data["match"]}, confidence={data["confidence"]:.2f})</figcaption></figure>'
    boundary_note = ('本次直接执行发布 PPO，未启用可行性过滤、主动扫视、语义航点、颜色候选或 Qwen 候选外观复核。'
                     '目标定位由原阈值 Grounding DINO 独立完成，检测后按 RGB-D 估计坐标接近。'
                     if profile.get('paper_protocol') else
                     '本次使用配置中启用的工程控制，包括动作可行性过滤、主动观察、语义记忆引导和候选外观复核；'
                     '实际触发情况由事件与统计记录给出，这些额外控制不能算成原 PPO 的未经修改性能。')
    boundary_note += (f" 当前视锥外历史体素按实际 {profile.get('camera_fov_degrees', 90)}° 视场近似计算，未验证遮挡。"
                      '没有使用目标标注规划航线，没有训练模型；本页展示一次运行机制，不作全基准性能结论。')
    (directory / 'mission.html').write_text(f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>{escape(profile['title_zh'])}</title><style>body{{background:#0c1422;color:#dbe6f5;font:17px system-ui;max-width:1200px;margin:40px auto;padding:0 24px}}
video,.timeline{{width:100%;border-radius:12px}}a{{color:#72d5e5}}p,li{{line-height:1.8}}section{{background:#172539;padding:20px;border-radius:12px;margin:20px 0}}</style>
<h1>{escape(profile['title_zh'])}</h1><p>{escape(profile['goal_zh'])}</p>
<video controls poster="demo.png" src="demo.mp4"></video>
<section><h2>实测结果</h2><p>{result['control_actions']} 个动作，{result['semantic_updates']} 轮语义地图更新，{result['detector_cycles']} 轮独立扫描。
{delay_text}
最多连续 {result['max_actions_on_one_semantic_version']} 个动作读取同一版语义地图；已观察过、当前视锥外仍保留的历史体素最多 {result['historic_voxels_retained_outside_view']} 个。</p>
<p>目标搜索结果：{outcome}。</p><ul>{checks}</ul></section>
<h2>论文设计目的如何体现</h2><p>三维地图保存历史语义，转向后已见区域仍在；低频 Qwen / DINO / SAM 建图与动作决策解耦；控制读取已有语义记忆，同时用最新深度维护障碍图。下图来自本次真实事件时间，橙色区域为明确标注的延迟注入。</p>
<img class="timeline" src="mission_timeline.png"><h2>候选目标核对</h2>{candidates or '<p>本次尚无候选目标进入外观核对；不会伪造确认结果。</p>'}
<section><h2>运行配置与边界</h2><p>{boundary_note}</p></section>
<p>{performance_link}<a href="demo.mp4">视频</a> · <a href="mission_summary.json">设计验证数据</a> · <a href="mission_events.jsonl">原始事件</a> · <a href="demo.html">基础链路报告</a></p></html>''', encoding='utf-8')
