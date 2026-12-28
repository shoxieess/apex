import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from uav_search.grpo_stage6 import read, scenario
from uav_search.grpo_stage9 import layouts, local_spec, poses
from uav_search.stage9_audit import changes, credits
from uav_search.stage9_results import top_weights
from uav_search.stage9_teacher import packet, queries


def test_layouts_counterbalance_both_approaches_and_actions():
    spec = read(Path('configs/grpo_stage8.json'))
    config = read(Path('configs/grpo_stage9.json'))
    rows = layouts(config)
    assert rows == layouts(config)
    for r in 'AB':
        for angle in (0, 90, 180, 270):
            assert sum(x['receiver'] == r and x['quadrant'] == angle for x in rows) == 3
    for row in rows:
        task, opts, _ = scenario(local_spec(spec, row), 'train')
        initial = poses(row, 'base', task.cruise_z, opts.step_m)
        for key, n in [('m', row['sender']), ('y', row['receiver']), ('z', row['receiver'])]:
            points = []
            for a in range(4):
                end = poses(row, f'{key}{a}', task.cruise_z, opts.step_m)
                points.append(end[n][0])
                assert np.linalg.norm(end[n][0] - initial[n][0]) == pytest.approx(4)
                for j, who in enumerate('AB'):
                    assert task.aircraft[j].contains(end[who][0], margin=1.5)
                    if who != n:
                        assert np.array_equal(end[who][0], initial[who][0])
            assert len(np.unique(points, axis=0)) == 4


def test_credit_and_threshold_require_two_replications_and_two_comparisons():
    values = np.array([[[0.1, 0.1], [0.6, 0.2], [0.4, 0.5], [0.4, 0.1], [0.4, 0.1]]])
    g, d = credits(values)
    np.testing.assert_allclose(d.sum(1), 0, atol=1e-12)
    assert g[0, 0, 0] == pytest.approx(0.5)
    assert d[0, 0, 0] == pytest.approx(0.2)
    assert not changes(g, d, 0.05)[0, 0]
    assert changes(np.full_like(g, 0.05), np.full_like(d, 0.05), 0.05).all()
    assert not changes(np.zeros_like(g), np.ones_like(d), 0.05).any()
    g2, d2 = credits(values + 0.1)
    np.testing.assert_allclose(g, g2)
    np.testing.assert_allclose(d, d2)


def test_ranking_ties_do_not_favor_action_order():
    scores = np.array([[1.0, 1.0, 1.0, 1.0], [0.3, 0.7, 0.2, 0.3]])
    np.testing.assert_allclose(top_weights(scores, 2), [[0.5, 0.5, 0.5, 0.5], [0.5, 1, 0, 0.5]])
    assert top_weights(scores, 4).sum() == 8
    with pytest.raises(ValueError):
        top_weights(scores, 0)


def test_teacher_receives_no_identity_absolute_coordinates_or_results():
    frame = SimpleNamespace(position=np.array([-100.0, 153.0, 0]), yaw_deg=90)
    origin = np.array([-100.0, 153.0, 0])
    view = ('source', 'A', 'secret', np.ones((1, 1, 1, 2)), np.zeros((1, 1, 1), int), ['boat'])
    assert packet(view, origin, frame)[0]['centre_m'] == [2.5, -2.5]
    memory = SimpleNamespace(views=[view], memory=SimpleNamespace(origin=origin))
    saved = dict(memory=memory, frames={'B': frame}, prior=view, sham=view)
    saved.update({f'm{a}': view for a in range(4)})
    items = list(queries(saved, dict(receiver='B', id='pair-00'), 'find a boat'))
    assert len(items) == 16
    for key, _, state in items:
        assert set(state) == {'target', 'axes', 'receiver_local_map', 'earlier_shared_map', 'move'}
        assert not any(
            token in json.dumps(state)
            for token in ['pair-00', 'secret', '-100', '153', 'success', 'object_position']
        )
        assert bool(state['earlier_shared_map']) == (key.split('-')[-1] in ('prior', 'sham'))
