import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.chain_credit import impact, rebuild, teacher_view, trace
from uav_search.fleet_grpo import FleetGRPO
from uav_search.fleet_mappo import Transition
from uav_search.fleet_memory import FleetMemory
from uav_search.fleet_search import load_profile
from uav_search.grpo_stage2 import Study
from uav_search.train_fleet import Episode, SharedClues


def test_masked_receiver_repool_and_trace():
    task, _ = load_profile(Path('configs/fleet_cabinlake_hut.json'), 2)
    actor = FleetGRPO(task, 12)
    memory = FleetMemory(task)
    bank = SharedClues(memory, 30)
    frames = {a.uav_id: SimpleNamespace(position=np.array(a.spawn_ned), yaw_deg=180) for a in task.aircraft}
    masks = {'A': np.array([False, True, False, False]), 'B': np.ones(4, bool)}
    events, steps = [], []
    for tick in range(2):
        now = 10 + tick
        snapshot = memory.snapshot(None, 0)
        fused = bank.fuse(snapshot, now)
        obs = {n: bank.read(fused, f)[0] for n, f in frames.items()}
        state, decisions = actor.joint(fused[0], obs, frames, memory.origin, masks, 'g', tick, True)
        steps.append(Transition(decisions, state, 0, 0, {}))
        for n, f in frames.items():
            key = decisions[n].action_id
            events.append(
                {
                    'event': 'decision',
                    'sim_tick': tick,
                    'uav_id': n,
                    'action_id': key,
                    'sim_time_ns': now,
                    'map_version': snapshot.version,
                    'position_ned': f.position.tolist(),
                    'yaw_deg': f.yaw_deg,
                    'turn_deg': 0,
                    'action_mask': masks[n].tolist(),
                    'visible_peer_evidence_ids': ['B1'] if tick and n == 'A' else [],
                }
            )
            detections = (
                [
                    {
                        'uav_id': n,
                        'capture_ns': now,
                        'cell': [16, 18, 5],
                        'confidence': 0.6 if n == 'A' else 0.8,
                        'evidence_id': n + '1',
                        'source_action_id': key,
                        'point_ned': [0, 0, 0],
                        'camera_ned': [10, 10, 10],
                        'label': 'hut',
                    }
                ]
                if not tick
                else []
            )
            events.append(
                {'event': 'action_feedback', 'uav_id': n, 'action_id': key, 'detections': detections}
            )
            _, commits = bank.publish(detections, tick)
            events.extend(dict(event='map_commit', **c) for c in commits)
    # Removing B restores weaker A at the same voxel, in all branches.
    masked = rebuild(state, bank, bank.fuse(snapshot, 11, exclude='B1'), frames)
    torch.testing.assert_close(masked, rebuild(state, bank, bank.fuse(snapshot, 11, only_source='A'), frames))
    assert masked[0, :50].max().item() == pytest.approx(0.6)
    assert masked[:, 150:200].max().item() == pytest.approx(0.6)
    ep = Episode(steps, events, 0, {'correct_localization': True, 'reward': 52})
    graph = trace(actor, task, 30, ep)
    assert len(graph['cross_uav']) == 1
    edge = graph['cross_uav'][0]
    assert edge['source'] == 'g:B:0' and edge['response'] == 'g:A:1'
    assert edge['delta'] == edge['tv'] == 0  # forced action
    assert 'correct_localization' not in json.dumps(teacher_view(graph))
    assert 'reward' not in json.dumps(teacher_view(graph))
    steps[-1].state[0, 0] += 1
    with pytest.raises(ValueError, match='reproduce'):
        trace(actor, task, 30, ep)


def test_signed_impact():
    effect = impact(torch.tensor([0.2, 0.8]), torch.tensor([0.6, 0.4]), 0)
    assert (effect['best'], effect['alt']) == (1, 0)
    assert effect['delta'] == pytest.approx(-0.4)
    assert effect['tv'] == pytest.approx(0.4)


def test_chain_rejects_vlm(tmp_path):
    spec = json.loads(Path('configs/grpo_stage4.json').read_text())
    assert spec['chain'] and not spec['verified']
    with pytest.raises(ValueError, match='removed visual verifier'):
        Study(tmp_path, dict(spec, verified=True))


def test_earlier_stop_is_not_a_different_action():
    from uav_search.chain_audit import first_divergence

    row = {'event': 'decision', 'sim_tick': 0, 'uav_id': 'A', 'action': 1}
    assert first_divergence([row, dict(row, sim_tick=1)], [row]) is None
    assert first_divergence([row], [dict(row, action=2)]) == 0


def test_direction_has_no_initial_bias_and_excludes_own():
    from uav_search.grpo_stage5 import DirectionalGRPO

    task, _ = load_profile(Path('configs/fleet_cabinlake_hut.json'), 2)
    frame = SimpleNamespace(position=np.zeros(3), yaw_deg=0.0)
    clue = {'uav_id': 'A', 'point_ned': [0.0, 5.0, 0.0], 'confidence': 0.9}
    model = DirectionalGRPO(task, 42, 0.05)
    assert not model.peer_direction('A', frame, [clue]).any()
    angles = model.peer_direction('B', frame, [clue])
    assert int(angles.argmax()) == 2
    x = torch.randn(2, 309)
    torch.testing.assert_close(model(torch.cat((x, angles.expand(2, -1)), 1)), FleetGRPO(task, 42)(x))


def test_correctness_sign_and_dependency_gradient():
    from uav_search.grpo_stage5 import Credit, DirectionalGRPO

    task, _ = load_profile(Path('configs/fleet_cabinlake_hut.json'), 2)
    actor = DirectionalGRPO(task, 42, 0.05)
    state = torch.zeros(2, 313)
    state[1, 309] = 0.8
    step = SimpleNamespace(state=state)
    d = SimpleNamespace(action=0, mask=np.ones(4, bool))
    alts = {'b': (step, 1, d, torch.zeros_like(state))}
    graph = {
        'actions': [{'id': k, 'tick': i, 'forced': False, 'blocked': None} for i, k in enumerate('ab')],
        'geometric_pair': {
            'sources': ['a', 'b'],
            'responses': ['b'],
            'alternatives_without_action': {'a': 0},
        },
    }
    spec = {'discount': 0.9, 'teacher_weight': 0.25, 'dependency_weight': 0.5}
    for correct in [True, False]:
        actor.zero_grad()
        batch = [SimpleNamespace(result={'correct_localization': correct})]
        credit = Credit(batch, [graph], [alts], {'a': 0.8, 'b': 0.9}, spec)
        assert len(credit.links) == 1
        if not correct:
            assert max(credit.terms.values()) < 0
        credit.loss(actor, {id(step): actor(state)}).backward()
        assert bool(actor.gain.grad < 0) == correct
    graph['actions'][1]['forced'] = True
    assert not Credit(batch, [graph], [alts], {'a': 0.8, 'b': 0.9}, spec).links


def test_remove_whole_action_for_final_support():
    from uav_search.grpo_stage5 import grounding_support

    _, options = load_profile(Path('configs/fleet_cabinlake_hut.json'), 2)
    a = {
        'event': 'map_commit',
        'uav_id': 'A',
        'cell': [1, 2, 3],
        'committed_tick': 0,
        'point_ned': [0, 0, 1],
        'capture_ns': 4,
        'camera_ned': [-15, 0, 0],
        'evidence_id': 'a',
        'source_action_id': 'a0',
    }
    b = dict(a, uav_id='B', capture_ns=6, camera_ned=[15, 0, 0], evidence_id='b', source_action_id='b1')
    events = [
        a,
        dict(a, cell=[1, 2, 4], evidence_id='a2'),
        {'event': 'action_feedback', 'sim_tick': 1, 'detections': [b]},
        {'event': 'cross_uav_grounding', 'sim_tick': 1},
    ]
    pair = {'pair': ['a', 'b'], 'sources': ['a0', 'b1']}
    assert grounding_support(events, pair, options) == {'a0': 0, 'b1': 0}
    events[1]['source_action_id'] = 'a_other'
    assert grounding_support(events, pair, options) == {'a0': 1, 'b1': 0}
