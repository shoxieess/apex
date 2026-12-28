from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.fleet_mappo import Decision, Transition
from uav_search.grpo_stage7 import HandoffCredit, candidates, evaluate
from uav_search.waypoint_branch import ViewBank, pose_key

SPEC = {
    'min_score': 0.5,
    'min_delta': 0.0001,
    'steps': 12,
    'teacher_weight': 0.25,
    'branch_weight': 0.5,
    'dependency_weight': 0.5,
}


def example():
    events = []
    for t in range(2):
        actions = [
            {
                'uav': n,
                'id': f'{n}{t}',
                'tick': t,
                'action': 0,
                'blocked': None,
                'legal': [0, 1],
                'end': [0, 0, 0],
                'xyz': [0, 0, 0],
                'yaw': 0,
                'visible_peer_sources': ['A0'] if t and n == 'B' else [],
            }
            for n in 'AB'
        ]
        events.append(
            {
                'tick': t,
                'input_hash': str(t),
                'actions': actions,
                'peer_effects': {'B1': [{'source': 'A0', 'delta': 0.02}]} if t else {},
            }
        )
    trial = {'pair_delta': 0.02, 'flip': True, 'withdrawn_action': 1}
    main = SimpleNamespace(
        timeline=events,
        result={
            'safety_violation': None,
            'ticks': 2,
            'correct_localization': True,
            'confirmation': {'uav': 'B', 'point_ned': [1, 2, 3]},
        },
    )
    arms = {'fresh': deepcopy(main)}
    for i, role in enumerate(['sender', 'receiver']):
        trial[role] = {
            'tick': i,
            'uav': 'AB'[i],
            'key': 'AB'[i] + str(i),
            'original': 0,
            'alternative': 1,
            'score': 0.8,
        }
        ctl = deepcopy(main)
        ctl.timeline = ctl.timeline[i:]
        arms[role + '_control'] = ctl
        changed = deepcopy(ctl)
        changed.timeline[0]['actions'][i]['action'] = 1
        changed.timeline[-1]['actions'][1]['action'] = 1
        changed.result['correct_localization'] = False
        arms[role] = changed
    return main, trial, arms


def test_teacher_and_map_gate():
    ep, _, _ = example()
    scores = {'A0': 0.8, 'B1': 0.8}
    assert len(list(candidates(ep.timeline, scores, SPEC))) == 1
    assert not list(candidates(ep.timeline, dict(scores, A0=0.49), SPEC))
    ep.timeline[-1]['actions'][1]['visible_peer_sources'] = []
    assert not list(candidates(ep.timeline, scores, SPEC))


def test_intervene_one_vehicle_only():
    ep, t, arms = example()
    arms['sender'].timeline[0]['actions'][1]['action'] = 1
    with pytest.raises(ValueError, match='isolated'):
        evaluate(ep, t, arms, SPEC)


@pytest.mark.parametrize(
    'condition', ['verified', 'drift', 'blocked', 'no_flip', 'censored', 'fresh_drift', 'provider_hit']
)
def test_handoff_gate_and_learning(condition):
    ep, t, arms = example()
    if condition == 'drift':
        arms['sender_control'].timeline[1]['input_hash'] = 'other'
    if condition == 'blocked':
        arms['sender'].timeline[0]['actions'][0]['blocked'] = 'depth'
    if condition == 'no_flip':
        t.update(flip=False, withdrawn_action=0)
    if condition == 'censored':
        arms['sender'].timeline.pop()
        arms['sender'].result['ticks'] = 1
    if condition == 'fresh_drift':
        arms['fresh'].timeline[1]['actions'][1]['action'] = 1
    if condition == 'provider_hit':
        for e in [ep, arms['sender_control'], arms['receiver_control'], arms['fresh']]:
            e.result['confirmation']['uav'] = 'A'
    result = evaluate(ep, t, arms, SPEC)
    assert result['joint'] == (condition in ('verified', 'fresh_drift'))
    assert result['fresh_match'] == (condition != 'fresh_drift')
    assert result['valid'] == (condition not in ('blocked', 'drift'))
    ep.result['trial'] = result
    ep.steps = [
        Transition(
            {n: Decision(f'{n}{i}', {}, np.ones(4, bool), 0, 0.0) for n in 'AB'},
            torch.zeros(2, 313),
            0.0,
            0.0,
            {},
        )
        for i in range(2)
    ]
    scores = {f'{n}{i}': 0.8 for n in 'AB' for i in range(2)}
    credit = HandoffCredit([ep], scores, SPEC, [{'B1': torch.zeros(2, 313)}])
    assert len(credit.links) == 1 + int(result['valid'])
    assert sum(row['shared'] > 0 for row in credit.rows) == 2 * int(result['joint'])
    assert credit.terms['B1'] > 0 and (credit.terms['A0'] > 0) == result['valid']
    assert (credit.links[-1][-1] is not None) == t['flip']


def test_views_are_scoped_to_drone_pose_time_and_episode():
    a, b = ViewBank(None), ViewBank(None)
    key = pose_key(1, 'A', [1, 2, 3], 359)
    a.frames[key] = 1
    assert pose_key(1, 'A', [1, 2, 3], -1) in a.frames
    assert key not in b.frames
    assert pose_key(2, 'A', [1, 2, 3], 359) not in a.frames
    assert pose_key(1, 'B', [1, 2, 3], 359) not in a.frames
    assert pose_key(1, 'A', [1, 3, 3], 359) not in a.frames


def test_restore_sender_layer_only():
    from uav_search.handoff_rescue import restore_view

    other = ('other', 'A', 23)
    prior = ('B:1', 'B', 45)
    now = ('B:1', 'B', 78)
    current = SimpleNamespace(views=[other, now], geometry=object())
    old = SimpleNamespace(views=[prior], geometry=object())
    recovered = restore_view(current, old, 'B:1')
    assert recovered.views == [other, prior] and recovered.geometry is current.geometry
    assert current.views == [other, now]
    with pytest.raises(ValueError):
        restore_view(current, old, 'missing')


def test_sender_earlier_stop_cannot_imply_recipient_used_it():
    from uav_search.handoff_rescue import same_prefix

    ep, t, arms = example()
    assert same_prefix(ep, arms['sender'], t['sender'], t['receiver'])
    arms['sender'].timeline[0]['actions'][1]['end'] = [1, 2, 3]
    assert not same_prefix(ep, arms['sender'], t['sender'], t['receiver'])
