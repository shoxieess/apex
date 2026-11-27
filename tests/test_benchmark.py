import json
from pathlib import Path
import pytest

from uav_search.benchmark import make_profile, summarize
from uav_search.cli import validate_mission_profile


def test_official_profile_preserves_description_and_has_no_task_hints():
    task = json.loads(Path('uav_search/task_map/val_tasks.json').read_text())[65]
    profile = make_profile(task)
    assert profile['description'] == task['description']
    assert profile['paper_protocol'] and profile['max_steps'] == 200
    assert not any(key in profile for key in ['detector_color_hint', 'active_scan_distance_m',
                                              'semantic_waypoint_control', 'semantic_delay_seconds'])


def test_subset_statistics_include_failed_navigation(tmp_path):
    (tmp_path/'protocol.json').write_text(json.dumps({'task_ids':[1,2]}))
    for tid, success in [(1,True),(2,False)]:
        case = tmp_path/f'task_{tid}'
        case.mkdir()
        (case/'task.json').write_text(json.dumps({'map':'CabinLake','object_name':'Boat'}))
        (case/'mission_events.jsonl').write_text('\n'.join(json.dumps({'kind':'action_selected','time':t})
                                                        for t in [0,2,5]))
        (case/'performance.json').write_text(json.dumps({'task_complete':success,
            'navigation_success':success,'navigation_error_m':5 if success else 45,
            'oracle_success':success,'spl_reference':.8 if success else 0,
            'collision_free_distance_m':100,'termination_reason':'detection_success' if success else 'collision'}))
    result = summarize(tmp_path)['aggregate']
    assert result['episodes_evaluated'] == 2
    assert result['sr_percent'] == 50 and result['ne_m'] == 25
    assert result['spl_percent'] == 40 and result['osr_percent'] == 50
    assert result['mean_action_interval_s'] == 2.5
    assert not result['full_benchmark_reproduced']


def test_demo_extensions_cannot_be_reported_as_released_policy():
    validate_mission_profile({'paper_protocol':True})
    with pytest.raises(ValueError, match='active_scan_distance_m'):
        validate_mission_profile({'paper_protocol':True, 'active_scan_distance_m':18})
