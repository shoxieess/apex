from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.grpo_stage6 import read
from uav_search.grpo_stage8 import layouts
from uav_search.handoff_table import projected_message
from uav_search.mediation_audit import interval, path_evidence
from uav_search.mediation_grpo import advantage


def test_preassigned_layouts_and_counterbalanced_turns():
    s = read(Path('configs/grpo_stage8.json'))
    rows = layouts(s)
    assert rows == layouts(s)
    assert len({r['seed'] for r in rows}) == 40
    for phase, n in [('train', 16), ('test', 24)]:
        cohort = [r for r in rows if r['phase'] == phase]
        assert len(cohort) == n
        for role in 'AB':
            for a in [1, 2]:
                assert sum(r['sender'] == role and r['source']['inward'] == a for r in cohort) == n // 4
        assert all(sorted(r['moves']) == [0, 1, 2, 3] for r in cohort)


def test_direction_channels_are_semantic_and_rotate_with_receiver():
    layer = np.zeros((2, 2, 1, 2))
    layer[..., 0] = 0.8
    ids = np.array([[[-1], [1]], [[0], [-1]]])
    view = ('source', 'B', 'view', layer, ids, ['boat', 'hut'])
    frame = SimpleNamespace(position=np.array([2.5, 2.5, 0]), yaw_deg=0)
    assert not projected_message(None, frame, np.zeros(3), 'Boat').any()
    result = projected_message(view, frame, np.zeros(3), 'Boat')
    assert result[0].argmax() == 0 and result[1].argmax() == 2
    frame.yaw_deg = 90.0
    assert projected_message(view, frame, np.zeros(3), 'Boat')[0].argmax() == 1


@pytest.mark.parametrize('y', [torch.zeros(4), torch.ones(4)])
def test_no_role_credit_when_every_action_has_same_outcome(y):
    p = torch.tensor([0.5, 0.5])
    q = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.5, 0, 0.25, 0.25]])
    a, b, _ = advantage(p, q, y, torch.rand(2, 4, 2))
    assert not a.any() and not b.any()


def test_sign_follows_outcome_not_arm():
    p = torch.tensor([0.5, 0.5])
    q = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.5, 0, 0.25, 0.25]])
    y = torch.tensor([1.0, 0.0, 0.0, 0.0])
    scores = torch.rand(2, 4, 2)
    a, b, data = advantage(p, q, y, scores)
    assert data['source'] == [-0.25, 0.25] and data['shared'][0][0] == 0
    c, d, _ = advantage(p.flip(0), q.flip(0), y, scores.flip(0))
    torch.testing.assert_close(c, a.flip(0))
    torch.testing.assert_close(d, b.flip(0))
    _, _, same = advantage(p, q[[0, 0]], y, scores)
    assert same['source'] == [0.0, 0.0]


def test_strict_chain_requires_rescue_and_independent_repetition():
    live = {
        name: {'action': a, 'success': a == 0}
        for name, a in zip(('inward', 'outward', 'hidden', 'rescue'), (0, 1, 2, 0), strict=True)
    }
    y = [[1, 0, 0, 0], [1, 0, 0, 0]]
    assert path_evidence(live, y, 0)['strict']
    assert not path_evidence(live, y, 1)['chain']
    y[1][2] = 1
    assert not path_evidence(live, y, 0)['strict']
    live['rescue']['success'] = False
    assert not path_evidence(live, y, 0)['chain']


def test_bootstrap_preserves_role_counts():
    result = interval([0.0, 1.0, 0.0, 1.0], 100)
    assert result['low'] == result['high'] == 0.5
