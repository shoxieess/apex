"""Verify and render a fleet pilot archive without AirSim or model services."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import airsim
import numpy as np
from PIL import Image

from uav_search.fleet_contracts import TaskAssignment
from uav_search.fleet_search import load_profile
from uav_search.to_map_numpy import depth_image_to_world_points


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def artifact(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Archive reference is outside the run directory: {name}')
    return path


def reproject(root, evidence):
    depth = np.load(artifact(root, evidence['depth']), allow_pickle=False)
    with Image.open(artifact(root, evidence['rgb'])) as image:
        width, height = image.size
        if list(image.size) != evidence['rgb_size']:
            raise ValueError('RGB evidence resolution changed')
        image.verify()
    x1, y1, x2, y2 = evidence['detector_box']
    h, w = depth.shape
    u = int(np.clip((x1 + x2) * .5 * w / width, 0, w-1))
    v = int(np.clip((y1 + y2) * .5 * h / height, 0, h-1))
    patch = depth[max(0, v-1):v+2, max(0, u-1):u+2]
    valid = patch[np.isfinite(patch) & (patch > 0) & (patch < 250)]
    if not len(valid):
        raise ValueError('Missing depth at detection')
    representative = np.full(depth.shape, np.nan)
    representative[v, u] = np.median(valid)
    points = depth_image_to_world_points(representative, evidence['camera_fov_deg'],
                                         airsim.Vector3r(*evidence['camera_ned']),
                                         airsim.Quaternionr(*evidence['camera_quaternion_xyzw']))
    return points[v * w + u]


def percentiles(values):
    if not len(values):
        return None
    p50, p95 = np.percentile(values, [50, 95])
    return dict(p50=float(p50), p95=float(p95))


def event_time(event):
    return event.get('monotonic_s', event['sent_at'])


def timing_metrics(events):
    started = next(event_time(event) for event in events if event['kind'] == 'task_progress'
                   and event['phase'] == 'searching')
    decisions, ages = defaultdict(list), defaultdict(list)
    for event in events:
        if event['kind'] != 'search_decision':
            continue
        decisions[event['uav_id']].append(event_time(event))
        for source in event['sources'].values():
            for metric in ('geometry_age_s', 'semantic_age_s'):
                if source.get(metric) is not None:
                    ages[metric].append(source[metric])
    candidate_at = next((event_time(event) for event in events if event['kind'] == 'review_assigned'), None)
    confirmed_at = next((event_time(event) for event in reversed(events)
                         if event['kind'] in ('cross_uav_confirmed', 'same_uav_confirmed')), None)
    return dict(decision_interval_s={name: percentiles(np.diff(times)) for name, times in decisions.items()},
                map_age_s={metric: percentiles(values) for metric, values in ages.items()},
                first_candidate_s=None if candidate_at is None else candidate_at - started,
                confirmation_s=None if confirmed_at is None else confirmed_at - started,
                inference_failures=sum(event['kind'] in ('semantic_unavailable', 'detection_unavailable') for event in events),
                discarded_results=sum(event['kind'] in ('semantic_discarded', 'detection_discarded') for event in events))


def verify_run(root, target_reference=None, *, expect_blocked_approach=False):
    root = root.resolve()
    launch_task, options = load_profile(root / 'fleet_profile.json')
    archive = root / 'fleet_assignments.json'
    tasks = ([TaskAssignment.from_dict(entry) for entry in json.loads(archive.read_text())]
             if archive.exists() else [launch_task])
    task = tasks[-1]
    reservations = {}
    regions_by_version = {}
    separation_by_version = {version.key: version.min_separation_m for version in tasks}
    for version in tasks:
        reservations.update({uav.uav_id: uav for uav in version.aircraft})
        regions_by_version[version.key] = reservations.copy()
    result = json.loads((root / 'fleet_result.json').read_text())
    events = read_rows(root / 'fleet_events.jsonl')
    telemetry = read_rows(root / 'fleet_telemetry.jsonl')
    paths, pairs = defaultdict(list), defaultdict(list)
    in_partition = True
    for row in telemetry:
        point = row['position_ned']
        paths[row['uav_id']].append(point)
        key = tuple(row.get('task_key', launch_task.key))
        pairs[row['sample_id']].append((point, key))
        region = regions_by_version[key][row['uav_id']]
        in_partition &= region.contains(point)
    distances = [(float(np.linalg.norm(np.subtract(a[0], b[0]))), separation_by_version[sample[-1][1]])
                 for sample in pairs.values() for a, b in combinations(sample, 2)]
    min_distance = min((distance for distance, _ in distances), default=None)
    good_motion = in_partition and all(paths[uav.uav_id]
                      and np.linalg.norm(np.ptp(np.asarray(paths[uav.uav_id])[:, :2], axis=0)) >= .8
                      and result['moves'][uav.uav_id] > 0 for uav in launch_task.aircraft)
    names = {uav.uav_id for uav in launch_task.aircraft}
    with np.load(root / 'fleet_maps.npz', allow_pickle=False) as maps:
        explored = maps['exploration']
        source_maps = [maps[f'explored_{name}'] for name in sorted(names)]
        deduplicated = np.array_equal(explored, np.logical_or.reduce(source_maps))
        observed_by_multiple = int(np.count_nonzero(np.sum(source_maps, axis=0) > 1))
        north, east, _ = maps['origin_ned']
        resolution = float(maps['resolution_m'])
        north_centres = north + (np.arange(explored.shape[0]) + .5) * resolution
        east_centres = east + (np.arange(explored.shape[1]) + .5) * resolution
        region = np.zeros(explored.shape[:2], dtype=bool)
        for aircraft in task.aircraft:
            n0, e0, n1, e1 = aircraft.region_xy
            region |= ((north_centres[:, None] >= n0) & (north_centres[:, None] <= n1)
                       & (east_centres[None, :] >= e0) & (east_centres[None, :] <= e1))
        covered_in_region = int(np.count_nonzero(explored[region]))
        overlapping_in_region = int(np.count_nonzero(np.sum(source_maps, axis=0)[region] > 1))
        all_layers = all(maps[layer].any() for layer in ('exploration', 'attraction', 'obstacle'))
        versions_match = int(maps['version']) == result['map_version']

    peer_decisions = {event['uav_id'] for event in events if event['kind'] == 'search_decision'
                      and event['peer_only_voxels'] > 0}
    peer_score_changes = sum(event.get('peer_changed_action_scores', 0) for event in events)
    semantic_sources = {event['uav_id'] for event in events if event['kind'] == 'map_commit'
                        and event['layer'] == 'attraction' and event['nonzero_voxels'] > 0}
    first_semantic = {name: next((event['sequence'] for event in events if event['kind'] == 'map_commit'
                                 and event['layer'] == 'attraction' and event['uav_id'] == name), None)
                      for name in names}
    asynchronous_movement = {event['uav_id'] for event in events if event['kind'] == 'movement'
                             and event['blocked'] is None and first_semantic[event['uav_id']] is not None
                             and event['sequence'] < first_semantic[event['uav_id']]}

    confirmation = result.get('confirmation') or {}
    views = confirmation.get('evidence', [])
    match_ok, review_trace, spread, baseline = False, False, None, None
    if len(views) == 2:
        first, review = views
        points = [reproject(root, view) for view in views]
        spread = float(np.linalg.norm(np.subtract(*points)))
        baseline = float(np.linalg.norm(np.subtract(first['camera_ned'], review['camera_ned'])))
        match_ok = (first['uav_id'] != review['uav_id'] and first['capture_ns'] < review['capture_ns']
                    and all(view['verification']['match'] and view['verification']['confidence'] >=
                            options.min_visual_confidence for view in views)
                    and all(np.allclose(point, view['point_ned'], atol=1e-4) for point, view in zip(points, views))
                    and np.allclose(np.mean(points, axis=0), confirmation['estimate_ned'], atol=1e-4)
                    and spread <= options.candidate_match_m and baseline >= options.review_baseline_m)
        review_id = confirmation['review_id']
        assigned = next((event['sequence'] for event in events if event['kind'] == 'review_assigned'
                         and event['review_id'] == review_id
                         and event['source_uav_id'] == first['uav_id'] and event['uav_id'] == review['uav_id']), None)
        review_trace = assigned is not None and any(event['kind'] == 'review_observation'
                       and event['review_id'] == review_id and event['observation_id'] == review['observation_id']
                       and event['sequence'] > assigned for event in events)

    checks = dict(partitioned_flight=good_motion, flight_safety=not result['collisions'] and not result['faults']
                  and not any(row['collision'] for row in telemetry) and min_distance is not None
                  and all(distance >= threshold for distance, threshold in distances)
                  and np.isclose(min_distance, result['minimum_separation_m']),
                  shared_map=deduplicated and observed_by_multiple > 0 and all_layers and versions_match
                  and peer_decisions == names and semantic_sources == names and peer_score_changes > 0,
                  asynchronous_search=asynchronous_movement == names,
                  cross_uav_review=match_ok and review_trace)
    reference_distance = None
    if task.completion_mode == 'approach':
        approach = result.get('approach') or {}
        approach_moves = [event for event in events if event['kind'] == 'approach_movement']
        owner = approach.get('uav_id')
        finish = next((event for event in reversed(events) if event['kind'] == 'approach_finished'), None)
        start = next(event for event in events if event['kind'] == 'task_progress' and event['phase'] == 'searching')
        if expect_blocked_approach:
            checks['safe_approach_blocked'] = (result['status'] == 'failed'
                and result['reason'] == 'no_waypoint_in_partition' and bool(finish) and not approach.get('success')
                and not approach_moves and not any(event['kind'] == 'approach_assigned' for event in events))
        elif approach.get('success') and finish and confirmation:
            position = np.asarray(approach['final_ned'])
            estimate_distance = np.linalg.norm(position - confirmation['estimate_ned'])
            checks['safe_approach'] = (result['reason'] == 'approach_completed'
                                       and {move['uav_id'] for move in approach_moves} == {owner}
                                       and all(move['blocked'] is None for move in approach_moves)
                                       and np.isclose(estimate_distance, approach['estimate_distance_m'])
                                       and estimate_distance <= task.approach_distance_m
                                       and event_time(finish) - event_time(start) <= task.timeout_s)
            if target_reference is not None:
                if (target_reference['target_id'] != task.target_id
                        or target_reference['coordinate_system'] != 'scene_ned_m'):
                    raise ValueError('Target reference identity or coordinate system mismatch')
                terminal_positions = paths.get(owner)
                if terminal_positions:
                    terminal = np.asarray(terminal_positions[-1])
                    reference_distance = float(np.linalg.norm(terminal - target_reference['position_ned']))
                checks['offline_target_distance'] = (reference_distance is not None
                                                      and reference_distance < target_reference['max_distance_m'])
        else:
            checks['safe_approach'] = False
    else:
        if expect_blocked_approach:
            raise ValueError('Blocked approach verification requires an approach profile')
        checks['cross_uav_review'] &= result['reason'] == 'cross_uav_confirmed'
    checks = {key: bool(value) for key, value in checks.items()}
    return dict(passed=all(checks.values()), checks=checks, measured=dict(
        minimum_separation_m=min_distance, telemetry_samples=len(telemetry), completed_moves=result['moves'],
        covered_voxels=int(np.count_nonzero(explored)), overlapping_voxels=observed_by_multiple,
        covered_in_assigned_partitions=covered_in_region,
        repeated_coverage_fraction=overlapping_in_region / covered_in_region if covered_in_region else None,
        peer_changed_action_scores=peer_score_changes, point_spread_m=spread, review_baseline_m=baseline,
        offline_target_distance_m=reference_distance), timing=timing_metrics(events))


def verify_degraded(root):
    events = read_rows(root / 'fleet_events.jsonl')
    result = json.loads((root / 'fleet_result.json').read_text())
    checks = dict(map_link_loss=False, map_link_restored=False, single_vehicle_loss=False, planner_cancel=False)
    loss = next((event for event in events if event['kind'] == 'map_sharing_changed'
                 and event['reason'] == 'injected_map_link_loss'), None)
    restored = next((event for event in events if event['kind'] == 'map_sharing_changed'
                     and event['reason'] == 'injected_map_link_restored'), None)
    fault = next((event for event in events if event['kind'] == 'execution_anomaly'
                   and event['reason'] == 'injected_vehicle_link_loss'), None)
    if loss and restored:
        peer = loss['uav_id']
        isolated = [event for event in events if loss['sequence'] < event['sequence'] < restored['sequence']]
        updates = [event for event in isolated if event['kind'] == 'map_commit' and event['layer'] == 'geometry'
                   and event['uav_id'] == peer]
        checks['map_link_loss'] = bool(updates and any(event['kind'] == 'search_decision' and event['uav_id'] != peer
              and event['sources'][peer]['depth'] < int(updates[-1]['observation_id'].rsplit('-', 1)[1])
              for event in isolated))
        checks['map_link_restored'] = bool(updates and any(event['kind'] == 'search_decision' and event['uav_id'] != peer
              and event['sequence'] > restored['sequence']
              and event['sources'][peer]['depth'] >= int(updates[-1]['observation_id'].rsplit('-', 1)[1]) for event in events))
    if fault:
        peer = fault['uav_id']
        later = [event for event in events if event['sequence'] > fault['sequence']]
        checks['single_vehicle_loss'] = (not result['collisions'] and len(result['faults']) == 1
             and any(event['kind'] == 'movement' and event['uav_id'] != peer and event['blocked'] is None for event in later)
             and any(event['kind'] == 'map_commit' and event['uav_id'] != peer and event['layer'] == 'geometry' for event in later)
             and not any(event['kind'] in ('search_decision', 'map_commit', 'review_observation')
                         and event.get('uav_id') == peer for event in later))
        checks['planner_cancel'] = result['reason'] == 'cancelled' and any(
            event['kind'] == 'command_ack' and event['command_id'] == 'exercise-planner-cancel' and event['accepted']
            for event in later)
    return dict(passed=all(checks.values()), checks=checks, result_reason=result['reason'])


def handoff_checks(root):
    launch, _ = load_profile(root / 'fleet_profile.json')
    expected = {uav.uav_id for uav in launch.aircraft}
    events = read_rows(root / 'fleet_events.jsonl')
    changed = next((e for e in events if e['kind'] == 'task_revision_effective'), None)
    if changed is None:
        return dict(revision_handoff=False, rsi_control=False)
    previous = [e for e in events if e['sequence'] < changed['sequence']]
    later = [e for e in events if e['sequence'] > changed['sequence']]
    revision = ({e['uav_id'] for e in previous if e['kind'] == 'revision_hold'
                 and e['command_id'] == changed['command_id']} == expected
                and any(e['kind'] == 'task_revision_rejected' and e['reason'] == 'vehicle_outside_revised_partition'
                        for e in previous)
                and any(e['kind'] in ('semantic_discarded', 'detection_discarded')
                        and e['source_task_key'] != changed['task_key'] for e in later)
                and all(e['task_key'] == changed['task_key'] for e in later if e['kind'] in (
                    'search_decision', 'movement', 'review_observation', 'approach_movement', 'map_commit')))
    request = next((e for e in later if e['kind'] == 'review_request_effective'), None)
    rsi = ({e['uav_id'] for e in previous if e['kind'] == 'pause_effective'} == expected
           and {e['uav_id'] for e in later if e['kind'] == 'resume_effective'} == expected
           and any(e['kind'] == 'command_ack' and e['source'] == 'rsi' and not e['accepted']
                   and e['reason'] == 'invalid_task_version' for e in later)
           and request is not None and any(e['kind'] == 'cross_uav_confirmed'
               and e['review_id'] == request['review_id'] and e['sequence'] > request['sequence'] for e in later))
    return dict(revision_handoff=revision, rsi_control=rsi)


def render_run(root):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    task, _ = load_profile(root / 'fleet_profile.json')
    result = json.loads((root / 'fleet_result.json').read_text())
    telemetry = read_rows(root / 'fleet_telemetry.jsonl')
    events = read_rows(root / 'fleet_events.jsonl')
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
    axes[0].set(title='AirSim tracks and shared coverage', xlabel='East (m)', ylabel='North (m)')
    with np.load(root / 'fleet_maps.npz', allow_pickle=False) as maps:
        north, east, _ = maps['origin_ned']
        cover = maps['exploration'].sum(axis=2)
        rows, cols = np.nonzero(cover)
        s = float(maps['resolution_m'])
        axes[0].scatter(east + (cols+.5)*s, north + (rows+.5)*s, c=cover[rows, cols], cmap='Blues',
                        marker='s', s=10, alpha=.34)
    for index, uav in enumerate(task.aircraft):
        n0, e0, n1, e1 = uav.region_xy
        color = f'C{index}'
        axes[0].add_patch(Rectangle((e0, n0), e1-e0, n1-n0, fill=False, linestyle='--', edgecolor=color))
        points = np.asarray([row['position_ned'] for row in telemetry if row['uav_id'] == uav.uav_id])
        if len(points):
            axes[0].plot(points[:, 1], points[:, 0], color=color, label=f'UAV {uav.uav_id}', linewidth=1.9)
    confirmation = result['confirmation']
    if confirmation:
        north, east, _ = confirmation['estimate_ned']
        axes[0].scatter(east, north, marker='*', c='#17212d', s=100, label='Target estimate')
        for axis, view in zip(axes[1:], confirmation['evidence']):
            with Image.open(artifact(root, view['rgb'])) as image:
                axis.imshow(image.convert('RGB'))
            x1, y1, x2, y2 = view['detector_box']
            axis.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor='#ffc04d', linewidth=2.2))
            axis.set_title(f"UAV {view['uav_id']} · {view['observation_id']}")
    approach = result.get('approach') or {}
    if approach.get('success'):
        moves = [e for e in events if e['kind'] == 'approach_movement' and e['uav_id'] == approach['uav_id']]
        for index, move in enumerate(moves):
            a, b = move['before_ned'], move['after_ned']
            axes[0].plot([a[1], b[1]], [a[0], b[0]], color='#843bb8', linewidth=2.3,
                         label='Final approach' if index == 0 else None)
        north, east, _ = approach['final_ned']
        axes[0].scatter(east, north, marker='X', c='#843bb8', s=50, label='Approach endpoint')
    axes[0].axis('equal')
    axes[0].legend(loc='best')
    for axis in axes[1:]:
        axis.axis('off')
    figure.savefig(root / 'fleet_evidence.png', dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--target-reference', type=Path, help='Optional offline NED target annotation for approach runs')
    parser.add_argument('--check-handoff', action='store_true', help='Require the live revision and RSI exercise')
    parser.add_argument('--expect-blocked-approach', action='store_true', help='Verify a constrained, rejected approach')
    args = parser.parse_args()
    root = args.output.resolve()
    reference = json.loads(args.target_reference.read_text()) if args.target_reference else None
    summary = verify_run(root, reference, expect_blocked_approach=args.expect_blocked_approach)
    if args.check_handoff:
        summary['checks'].update(handoff_checks(root))
        summary['passed'] = all(summary['checks'].values())
    text = json.dumps(summary, indent=2) + '\n'
    (root / 'fleet_acceptance.json').write_text(text)
    if summary['passed']:
        render_run(root)
    print(text, end='')
    if not summary['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
