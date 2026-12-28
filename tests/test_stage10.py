import numpy as np
import pytest
import torch

from uav_search.grpo_stage10 import group_adv, make_batch, update
from uav_search.stage9_perception import atomic
from uav_search.stage10_credit import Proposal, question, verify
from uav_search.stage10_policy import Controller, Rollouts, World, initial, starts
from uav_search.stage10_scene import point


@pytest.fixture
def graph(tmp_path):
    centres = [[0, 0], [20, 0], [40, 0]]
    settings = dict(
        sectors={'train': centres},
        ticks=12,
        branches=2,
        horizon=4,
        epochs=1,
        credit_weight=0.2,
        preference_weight=0.3,
        group_size=2,
    )
    (tmp_path / 'train').mkdir()
    for i in range(64):
        contents = {}
        for j, name in enumerate('ABC'):
            contents[name] = dict(
                xyz=point(centres[j], i // 4).tolist(),
                yaw=(i % 4) * 90,
                blocked=i // 4 in (0, 1),
                message=[dict(label='boat', xy=[6, 5], score=0.8, spread=1, count=2)],
                terminal=dict(hit={'confidence': 0.7} if i == 60 and j == 1 else None, success=True),
            )
        atomic(tmp_path / 'train' / f'{i:02}.json', contents)
    return World(tmp_path, settings, 'train')


def test_graph_filters_dead_ends(graph):
    assert not graph.valid[:8].any()
    assert all(graph.valid[v] for v in graph.move.ravel() if v >= 0)
    assert np.all(graph.valid[starts(43, 100, graph)])
    assert graph.move[20].tolist() == [36, 19, 25, -1]


def test_intervention_on_one_edge(graph):
    engine = Rollouts(graph, Controller())
    start = initial((20, 84, 148))
    ep = engine.play(start, np.random.default_rng(1), forced=(0, 0, 0))
    c = Proposal(0, 0, 0, 1, 0, 2, 1.0)
    _, _, a = c.states(ep, False)
    _, _, b = c.states(ep, True)
    assert a.poses == b.poses
    assert b.read(1)[0].tolist() == [-1, 84, -1]
    for j in (0, 2):
        np.testing.assert_array_equal(a.read(j), b.read(j))
    removed = c.ablate(b)
    assert removed.read(1)[1].tolist() == [-1, 100, 164]
    assert question(engine, c, ep, True)['earlier_shared'] == []
    assert question(engine, c, ep, False)['earlier_shared']
    assert question(engine, c, ep, False)['move'] == question(engine, c, ep, True)['move']


def test_rollouts_and_update(graph):
    engine = Rollouts(graph, Controller())
    rng = np.random.default_rng(1)
    state = initial((20, 84, 148))
    ep = engine.play(state, rng, forced=(0, 0, 0))
    c = Proposal(0, 0, 0, 1, 0, 2, 1.0)
    record, features = verify(engine, c, ep, graph.spec, rng)
    for cond in record['conditions']:
        assert not cond['credit'] or cond['credit'] * cond['net'] > 0 and cond['credit'] * cond['d'] > 0
        assert len(cond['team']) == 2
        for sample in cond['samples']:
            assert sample['value'] == pytest.approx(np.dot(sample['p'], sample['q']))
    verified = [(record, features)]
    batch = make_batch(engine, [ep, engine.play(state, rng)], verified, graph.spec)
    model = engine.model
    before = model.feasible.weight.detach().clone()
    update(model, torch.optim.Adam(model.parameters()), batch, verified, graph.spec)
    assert not torch.equal(before, model.feasible.weight)


def test_rewards_centered_per_start():
    np.testing.assert_allclose(group_adv([1.0, 1.0, 0.9, 0.1], 2), [0, 0, 1, -1])


def test_team_partition_exact_next_joint_and_survival(graph):
    from uav_search.stage10_credit import partition
    from uav_search.stage10_policy import utility

    engine = Rollouts(graph, Controller())
    # B goes from node 7 to 11 and can terminate facing east at node 15 on step two.
    state = initial((20, 92, 148))
    acts = (0, 0, 0)
    post, result, _ = graph.step(state, acts)
    assert result is None
    p = engine.policy(post)[0][1]
    immediate, mass, paths, cdf = partition(engine, state, acts)
    assert immediate == pytest.approx(p[0] * utility('correct', 2))
    assert mass == pytest.approx(1 - p[0])
    assert mass == pytest.approx(cdf[-1])
    assert all(s.poses[1] != 124 for s in paths)
    assert partition(engine, post, acts) == (utility('correct', 2), 0, [], [])


def test_geometry_only_never_uses_hidden_labels(graph, tmp_path):
    world = World(tmp_path, graph.spec, 'train', geometry_only=True)
    assert not any(world.term) and not any(world.data)
    assert not np.any(world.signal)
    np.testing.assert_array_equal(graph.move, world.move)
    state = initial((20, 84, 148))
    before = graph._features(state)
    graph.term[:] = [dict(hit=None, success=False)] * 192
    np.testing.assert_array_equal(graph._features(state), before)


def test_conflicting_team_hits_resolved_by_sensor_confidence(graph):
    state = initial((20, 84, 148))
    graph.term[36] = dict(hit=dict(confidence=0.8), success=True)
    graph.term[100] = dict(hit=dict(confidence=0.9), success=False)
    _, result, winner = graph.step(state, (0, 0, 0))
    assert (result, winner) == ('wrong', 1)
