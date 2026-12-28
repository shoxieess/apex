from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.fleet_grpo import FleetGRPO, team_advantages
from uav_search.fleet_mappo import BailianDecisionTeacher, Transition
from uav_search.fleet_memory import FleetMemory
from uav_search.fleet_search import load_profile
from uav_search.train_fleet import Episode, SharedClues


@pytest.fixture
def task():
    return load_profile(Path('configs/fleet_cabinlake_hut.json'), 2)[0]


def test_relative_reward_and_safety():
    failure = dict(correct_localization=False, capped_seconds=100.)
    success = dict(correct_localization=True, capped_seconds=25.)
    rewards, team = team_advantages([failure, success, dict(success, safety_violation='contact')], 100)
    np.testing.assert_allclose(rewards, [-.2, .95, -1])
    assert abs(team.mean()) < 1e-6 and team.std() == pytest.approx(1)
    assert not team_advantages([failure]*4, 100)[1].any()


def test_permutation_and_mask(task):
    actor = FleetGRPO(task, 42)
    memory = FleetMemory(task)
    clues = SharedClues(memory, 30)
    frames = {a.uav_id: SimpleNamespace(position=np.array(a.spawn_ned), yaw_deg=180) for a in task.aircraft}
    clues.publish([dict(uav_id='A', capture_ns=10, cell=[16, 18, 0], confidence=.6, evidence_id='e1'),
                   dict(uav_id='B', capture_ns=10, cell=[16, 18, 0], confidence=.8, evidence_id='e2')], 0)
    snapshot = memory.snapshot(None, 1.)
    fused = clues.fuse(snapshot, 11)
    assert [c['evidence_id'] for c in clues.global_winners(fused)] == ['e2']
    assert not clues.global_winners(clues.fuse(snapshot, 31_000_000_000))
    obs = {n: clues.read(fused, f)[0] for n, f in frames.items()}
    masks = dict(A=np.array([False, True, False, False]), B=np.zeros(4, bool))
    state, decisions = actor.joint(fused[0], obs, frames, memory.origin, masks, 'ep', 0, False)
    assert decisions['A'].action == 1 and decisions['B'] is None
    torch.testing.assert_close(actor(state.flip(0)), actor(state).flip(0))


def test_zero_team_teacher_and_replay(task):
    actor = FleetGRPO(task, 42)
    frames = {a.uav_id: SimpleNamespace(position=np.array(a.spawn_ned), yaw_deg=180) for a in task.aircraft}
    memory = FleetMemory(task)
    clues = SharedClues(memory, 30)
    fused = clues.fuse(memory.snapshot(None, 1.), 0)
    obs = {n: clues.read(fused, f)[0] for n, f in frames.items()}
    masks = {n: np.ones(4, bool) for n in frames}
    batch, scores = [], {}
    for i in range(3):
        state, ds = actor.joint(fused[0], obs, frames, memory.origin, masks, f'e{i}', 0, False)
        feedback = {n: dict(actor_eligible=True, teacher_eligible=i < 2) for n in frames}
        scores.update({d.action_id: float(n == 'B') for n, d in ds.items()})
        batch.append(Episode([Transition(ds, state, 0., 0., feedback)], [], 0.,
                             dict(correct_localization=False, capped_seconds=100.)))
    short = actor.update(batch, dict(list(scores.items())[:3]), .25, 100)
    assert short['grad_norm'] == 0 and short['teacher_applied'] == 0
    stats = actor.update(batch, scores, .25, 100)
    assert stats['teacher_applied'] == 4 and stats['score_mean'] == .5
    assert stats['replay_error'] < 1e-6 and stats['grad_norm'] > 0
    with pytest.raises(ValueError, match='frozen policy'):
        actor.update(batch, scores, .25, 100)


def test_teacher_observables_only(monkeypatch):
    teacher = object.__new__(BailianDecisionTeacher)
    decision = SimpleNamespace(action_id='a')
    step = Transition({'A': decision, 'B': None}, torch.zeros(1), 0, -1, {'A': {'teacher_eligible': True}})
    episode = Episode([step], [{'event': 'decision'}, {'event': 'action_feedback'}], 0, {'truth': 1})
    monkeypatch.setattr(teacher, 'score_action', lambda state, key: (key, state))
    assert teacher.scores(episode, 'hut') == [('a', dict(goal='hut', coordinate_system='scene_ned_m',
                                                        timeline=episode.timeline))]


def test_score_cache_uses_teacher_and_timeline(tmp_path):
    from uav_search.train_grpo import score_group

    calls = []

    def scores(episode, goal):
        calls.append(goal)
        return [('a', .8, 'ok', 'decision-model')]

    teacher = SimpleNamespace(model='decision-model', question='progress?', scores=scores, endpoint='test')
    batch = [Episode([], [{'event': 'decision'}], 0, {})]
    for _ in range(2):
        assert score_group(teacher, batch, 'goal', tmp_path, 0) == {'a': .8}
    assert len(calls) == 1
    teacher.question = 'changed'
    score_group(teacher, batch, 'goal', tmp_path, 0)
    batch[0].timeline.append({'event': 'action_feedback'})
    score_group(teacher, batch, 'goal', tmp_path, 0)
    assert len(calls) == 3


def test_pooled_attribution_discards_weaker_neighbor(task):
    memory = FleetMemory(task)
    bank = SharedClues(memory, 30)
    bank.publish([dict(uav_id='A', capture_ns=10, cell=[16, 18, 0], confidence=.6, evidence_id='weak'),
                  dict(uav_id='B', capture_ns=10, cell=[17, 18, 0], confidence=.8, evidence_id='strong')], 0)
    frame = SimpleNamespace(position=memory.origin + np.array([18, 18, 5])*5, yaw_deg=0)
    fused = bank.fuse(memory.snapshot(None, 0), 11)
    assert len(bank.read(fused, frame)[1]) == 2
    assert [c['evidence_id'] for c in bank.read(fused, frame, pooled=True)[1]] == ['strong']
    assert [c['evidence_id'] for c in bank.global_winners(fused)] == ['strong']
