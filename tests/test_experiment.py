import json
import base64
from pathlib import Path

import numpy as np
import pytest

from uav_search.experiment import assess_experiment, portable_html, ROOT


@pytest.fixture
def completed_experiment(tmp_path):
    task = next(t for t in json.loads((ROOT/'uav_search/task_map/val_tasks.json').read_text()) if t['task_id']==15)
    profile = {'description':task['description'],'verification_confidence':.75,
               'confirmation_baseline_m':3,'success_distance_m':10,'max_steps':200}
    metrics = {'task_complete':True,'target_confirmed':True,'navigation_error_m':5.,
               'collision_free':True,'termination_reason':'detection_success',
               'control_steps':10,'operational_error':None,'development_interruption':None}
    views = [{'position':[0,0,-20]}, {'position':[4,0,-20]}]
    events = [{'kind':'candidate_verified','match':True,'confidence':.9} for _ in views]
    events += [{'kind':'initial_observation_climb','start':task['start_position']}]
    events += [{'kind':'target_confirmed','views':views}]
    events += [{'kind':'target_approach_segment','segment':i} for i in range(3)]
    for name,value in [('task',task),('mission_profile',profile),('performance',metrics),
                       ('runtime_status',{'planning_cycles':2,'detection_cycles':5})]:
        (tmp_path/f'{name}.json').write_text(json.dumps(value))
    (tmp_path/'mission_events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    np.savez(tmp_path/'latest_maps.npz',attraction=np.ones((2,2,2,2)),
             exploration=np.ones((2,2,2)),obstacle=np.ones((2,2,2)))
    return tmp_path


def test_success_requires_actual_goal_completion(completed_experiment):
    assert assess_experiment(completed_experiment)['success']


@pytest.mark.parametrize('failure', ['budget_exhaustion','too_far','collision','no_confirmation','manual_interruption'])
def test_pipeline_operation_or_budget_end_cannot_be_reported_as_success(completed_experiment, failure):
    path = completed_experiment/'performance.json'
    metrics = json.loads(path.read_text())
    # Even an incorrect upstream task_complete=True must not pass independent acceptance.
    field,value = {'budget_exhaustion':('termination_reason','max_steps_reached'),
                   'too_far':('navigation_error_m',12.),'collision':('collision_free',False),
                   'no_confirmation':('target_confirmed',False),
                   'manual_interruption':('development_interruption','manual stop')}[failure]
    metrics[field]=value;path.write_text(json.dumps(metrics))
    assert not assess_experiment(completed_experiment)['success']


def test_rotating_in_place_cannot_replace_a_second_observing_position(completed_experiment):
    path = completed_experiment/'mission_events.jsonl'
    events = [json.loads(line) for line in path.read_text().splitlines()]
    next(e for e in events if e['kind']=='target_confirmed')['views'][1]['position']=[.5,0,-20]
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))
    assert not assess_experiment(completed_experiment)['success']


def test_claimed_positive_without_required_structure_is_not_success(completed_experiment):
    path = completed_experiment/'mission_profile.json'
    profile = json.loads(path.read_text());profile['verify_required_attributes']=True
    path.write_text(json.dumps(profile))
    assert not assess_experiment(completed_experiment)['success']


def test_changed_actual_spawn_is_not_official_experiment(completed_experiment):
    path = completed_experiment/'mission_events.jsonl'
    events = [json.loads(line) for line in path.read_text().splitlines()]
    next(e for e in events if e['kind']=='initial_observation_climb')['start']=[0,0,-20]
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))
    assert not assess_experiment(completed_experiment)['success']


def test_oversized_roof_cannot_pass_as_box_despite_positive_model_labels(completed_experiment):
    path=completed_experiment/'mission_profile.json'
    profile=json.loads(path.read_text());profile['candidate_max_extent_m']=6
    path.write_text(json.dumps(profile))
    path=completed_experiment/'mission_events.jsonl'
    events=[json.loads(line) for line in path.read_text().splitlines()]
    views=next(e for e in events if e['kind']=='target_confirmed')['views']
    for view in views:
        view['candidate_extent_m']=[12,6]
    path.write_text(''.join(json.dumps(e)+'\n' for e in events))
    assert not assess_experiment(completed_experiment)['success']


def test_model_labels_without_depth_wall_evidence_cannot_pass(completed_experiment):
    path=completed_experiment/'mission_profile.json'
    profile=json.loads(path.read_text());profile['require_depth_walls']=True
    path.write_text(json.dumps(profile))
    assert not assess_experiment(completed_experiment)['success']


def test_report_evidence_and_downloads_survive_copying_html_alone(tmp_path):
    from html.parser import HTMLParser

    class Assets(HTMLParser):
        def __init__(self):
            super().__init__()
            self.assets = []

        def handle_starttag(self, tag, attrs):
            self.assets.append((tag, dict(attrs)))

    image = b'actual saved evidence bytes'
    (tmp_path/'evidence.png').write_bytes(image)
    metadata = '{"success":true,"description":"绿色箱体"}'.encode()
    (tmp_path/'task.json').write_bytes(metadata)
    document = portable_html('''<!doctype html><img src="evidence.png" alt="真实证据">
<video src="workflow_demo.mp4" poster="evidence.png" controls></video>
<a href="task.json">任务</a><script>const message="a < b && c > d";</script>''', tmp_path)
    # The transferred page must no longer depend on either original file.
    (tmp_path/'evidence.png').unlink()
    (tmp_path/'task.json').unlink()
    parsed = Assets()
    parsed.feed(document)
    img = next(attrs for tag,attrs in parsed.assets if tag == 'img')
    video = next(attrs for tag,attrs in parsed.assets if tag == 'video')
    link = next(attrs for tag,attrs in parsed.assets if tag == 'a')
    assert base64.b64decode(img['src'].split(',',1)[1]) == image
    assert img['alt'] == '真实证据'
    assert video['poster'] == img['src']
    assert video['src'] == 'workflow_demo.mp4'
    assert link['download'] == 'task.json'
    assert base64.b64decode(link['href'].split(',',1)[1]) == metadata
    assert 'const message="a < b && c > d";' in document


def test_portable_export_keeps_existing_inline_assets_and_external_links(tmp_path):
    document = '<img src="data:image/png;base64,YQ=="><a href="https://example.com">来源</a>'
    assert portable_html(document,tmp_path) == document
