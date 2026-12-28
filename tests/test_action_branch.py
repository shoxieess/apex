from types import SimpleNamespace

import airsim
import numpy as np
import pytest
import torch
from PIL import Image

from uav_search.action_branch import choose
from uav_search.apex_branch_map import project_best
from uav_search.fleet_mappo import Decision, Transition
from uav_search.grpo_stage6 import BranchCredit, valid_pair


def test_apex_center_sample_and_exact_label():
    depth = np.ones((256, 256))
    depth[128, 128] = 17
    frame = SimpleNamespace(
        rgb=Image.new('RGB', (512, 512)),
        target=SimpleNamespace(
            depth=depth, fov=90, position=airsim.Vector3r(), orientation=airsim.to_quaternion(0, 0, 0)
        ),
        uav_id='A',
        key='A1',
    )
    result = {
        'text_labels': ['other', 'boat', 'boat'],
        'scores': [0.99, 0.8, 0.7],
        'boxes': torch.tensor([[0, 0, 10, 10], [210, 210, 302, 302], [140, 140, 150, 150]]),
    }
    assert project_best(result, frame, 'Boat')['point_ned'] == pytest.approx([17, 0, 0])
    assert project_best(result, frame, 'hut') is None


def test_select_only_free_intermediate_moves():
    actions = [{'id': str(t), 'tick': t, 'legal': [0, 1], 'blocked': None} for t in range(6)]
    actions[1]['legal'] = [1]
    actions[2]['blocked'] = 'blocked'
    events = [{'actions': [a]} for a in actions]
    scores = dict(zip(map(str, range(6)), [1.0, 0.99, 0.91, 0.5, 0.65, 1.0]))
    assert choose(events, scores, 0.5) == actions[4]
    assert choose(events, scores, 0.7) is None


def test_replay_fidelity():
    def make(action=0, position=1.0):
        return SimpleNamespace(
            result={
                'correct_localization': True,
                'safety_violation': None,
                'ticks': 2,
                'confirmation': {'uav': 'A', 'point_ned': [0, 0, position]},
            },
            timeline=[{'tick': t, 'actions': [{'action': action}]} for t in range(2)],
        )

    assert valid_pair(make(), make(), make(1))
    assert not valid_pair(make(), make(1), make(1))
    assert not valid_pair(make(), make(position=7), make(1))


@pytest.mark.parametrize(
    'effect,valid,sign', [(1.0, True, 1), (-1.0, True, -1), (0.0, True, 0), (1.0, False, 0)]
)
def test_signed_response_and_earlier_peer(effect, valid, sign):
    decisions = {n: Decision(n, {}, np.ones(4, bool), 0, 0.0) for n in 'AB'}
    step = Transition(decisions, torch.zeros(2, 313), 0, 0, {})
    trial = {
        'key': 'A',
        'source': 'B',
        'alternative': 2,
        'valid': valid,
        'effect': effect,
        'score': 0.8,
        'replacement_blocked': None,
    }
    ep = SimpleNamespace(result={'trial': trial, 'correct_localization': True}, timeline=[{}], steps=[step])
    credit = BranchCredit(
        [ep],
        {'A': 0.8, 'B': 0.8},
        {'dependency_weight': 0.5, 'teacher_weight': 0.25, 'branch_weight': 0.5},
        [{}],
    )
    assert np.sign(credit.terms['A']) == np.sign(credit.terms['B']) == sign
    assert bool(credit.links) == bool(sign)
    if sign:
        logits = torch.zeros(2, 4, requires_grad=True)
        credit.loss(None, {id(step): logits}).backward()
        assert np.sign(logits.grad[0, 0].item()) == -sign
        assert np.sign(logits.grad[0, 2].item()) == sign


def test_penalty_cannot_reward_early_miss():
    from uav_search.grpo_stage6 import verified_effect

    trial = {'effect': 0.15, 'replay': 'wrong', 'changed': 'timeout', 'valid': True}
    assert verified_effect(trial) == 0
    assert verified_effect(dict(trial, replay='success', replacement_blocked='blocked')) == 0


def test_repeated_controls_check_trajectory_and_point():
    from uav_search.branch_feedback import matching_controls

    def run(action=1, point=0.0):
        return SimpleNamespace(
            result={'confirmation': {'uav': 'B', 'point_ned': [point, 0.0, 0.0]}},
            timeline=[{'tick': 2, 'actions': [{'id': 'b', 'action': action, 'blocked': None}]}],
        )

    assert matching_controls(run(), run(point=1.0))
    assert not matching_controls(run(), run(point=3.0))
    assert not matching_controls(run(), run(action=0))


def test_presence_of_negative_replicated_feedback_reverses_gradient():
    from uav_search.branch_feedback import loss

    logits = torch.zeros(1, 4, requires_grad=True)
    item = {
        'state': None,
        'mask': torch.tensor([True, False, True, False]),
        'index': 0,
        'removed': None,
        'original': 0,
        'alternative': 2,
        'weight': -0.9,
    }
    loss(lambda state: logits, item).backward()
    assert logits.grad[0, 0] > 0 and logits.grad[0, 2] < 0
    assert logits.grad[0, 1] == 0


def test_source_ids_follow_upstream_voxel_winners():
    from uav_search.fleet_memory import SHAPE
    from uav_search.map_updating_numpy import map_update_simple

    attr = np.zeros((*SHAPE, 2), np.float32)
    attr[..., 1] = -1
    winners = np.full(SHAPE, -1, np.int32)
    args = (
        attr,
        np.zeros(SHAPE),
        [np.ones((4, 4), bool), np.ones((4, 4), bool)],
        [0.25, 0.8],
        airsim.Vector3r(),
        np.ones((4, 4)),
        90,
        airsim.Vector3r(),
        airsim.to_quaternion(0, 0, 0),
        0,
    )
    new = map_update_simple(*args, winner_ids=winners)
    old = map_update_simple(*args)
    np.testing.assert_array_equal(old[0], new[0])
    assert (winners == 0).any() and not (winners == 1).any()
