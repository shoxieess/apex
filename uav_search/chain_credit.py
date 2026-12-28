"""Post-flight action credit. Rebuild interest maps from the commits preceding each decision."""

import math
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import adaptive_max_pool3d

from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.fleet_memory import FleetMemory
from uav_search.train_fleet import SharedClues


class ChainTeacher(BailianDecisionTeacher):
    question = (
        'Did this action materially help the team locate the specified target? Score its own contribution. '
        'Trace evidence from source through later peer responses and intermediate moves to independent views. '
        'Reward a useful discovery, a necessary repositioning or verification even across multiple ticks. '
        'For handoff credit require prior map visibility, a consistent follow-up and evidence of policy dependence. '
        'delta is chosen action probability with minus without one clue. Tiny effects, forced moves and visibility '
        'alone are weak or no evidence of influence. A greedy flip is stronger. Distinguish independent finds. '
        'A geometric pair is only a hypothesis. Check labels, range, agreement and alternatives. '
        'Give low credit to misleading, duplicate or unrelated actions. Do not reward the entire winning path.'
    )


def max_pool(channel):
    return adaptive_max_pool3d(
        torch.as_tensor(np.ascontiguousarray(channel), dtype=torch.float32)[None], (2, 5, 5)
    ).flatten()


def rebuild(state, bank, fused, frames, actor=None):
    # Only the two interest blocks can change. Keep pose, geometry and all masks frozen.
    new = state.clone()
    new[:, :50] = max_pool(fused[0].attraction[..., 0].transpose(2, 0, 1))
    for i, (n, frame) in enumerate(frames.items()):
        if hasattr(actor, 'peer_direction'):
            new[i, 309:] = actor.peer_direction(n, frame, bank.global_winners(fused))
        local, _ = bank.read(fused, frame, pooled=True)
        new[i, 150:200] = max_pool(local['attraction_map_input'])
    return new


def distribution(logits, decision):
    return logits.masked_fill(~torch.as_tensor(decision.mask), -torch.inf).softmax(-1)


def impact(p, q, action):
    return {
        'p': float(p[action]),
        'without': float(q[action]),
        'delta': float(p[action] - q[action]),
        'tv': float((p - q).abs().sum() / 2),
        'best': int(p.argmax()),
        'alt': int(q.argmax()),
    }


@torch.no_grad()
def trace(actor, task, max_age, episode, *, alternatives=None):
    """Remove one active map record at a time, re-pool all branches including peer features."""
    memory = FleetMemory(task)
    bank = SharedClues(memory, max_age)
    snapshot = memory.snapshot(None, 0.0)
    events = episode.timeline
    commits = [e for e in events if e['event'] == 'map_commit']
    records = {(e['sim_tick'], e['uav_id']): e for e in events if e['event'] == 'decision'}
    feedback = {e['action_id']: e for e in events if e['event'] == 'action_feedback' and e['action_id']}
    detections = {c['evidence_id']: c for e in feedback.values() for c in e.get('detections', [])}
    pair = next((e['evidence_ids'] for e in events if e['event'] == 'cross_uav_grounding'), [])
    actions, edges, joint = [], [], []
    for tick, step in enumerate(episode.steps):
        names = list(step.decisions)
        obs = {n: records[tick, n] for n in names}
        now = obs[names[0]]['sim_time_ns']
        for c in commits:
            if c['committed_tick'] == tick - 1:
                if any(c['map_version'] > r['map_version'] for r in obs.values()):
                    raise ValueError('Future evidence')
                bank.at_cell[(c['uav_id'], *c['cell'])] = c
        frames = {
            n: SimpleNamespace(position=np.array(r['position_ned']), yaw_deg=r['yaw_deg'])
            for n, r in obs.items()
        }
        fused = bank.fuse(snapshot, now)
        if not torch.equal(rebuild(step.state, bank, fused, frames, actor), step.state):
            raise ValueError('Cannot reproduce frozen interest inputs')
        logits = actor(step.state)
        for i, (n, d) in enumerate(step.decisions.items()):
            if d is None:
                continue
            r, f = obs[n], feedback[d.action_id]
            p = distribution(logits[i], d)
            if abs(float(p[d.action].log()) - d.old_logp) > 1e-5:
                raise ValueError('Incorrect frozen actor')
            actions.append(
                {
                    'id': d.action_id,
                    'tick': tick,
                    'uav': n,
                    'version': r['map_version'],
                    'xyz': r['position_ned'],
                    'yaw': r['yaw_deg'],
                    'turn': r['turn_deg'],
                    'end': f.get('position_ned'),
                    'blocked': f.get('blocked'),
                    'forced': sum(r['action_mask']) == 1,
                    'repeated': f.get('repeated_view'),
                    'new_voxels': f.get('new_voxels'),
                    'observed': [c['evidence_id'] for c in f.get('detections', [])],
                }
            )
            own = rebuild(step.state, bank, bank.fuse(snapshot, now, only_source=n), frames, actor)
            q = distribution(actor(own)[i], d)
            joint.append(dict(action=d.action_id, **impact(p, q, d.action)))
            for c in bank.at_cell.values():
                if c['uav_id'] == n or not 0 <= now - c['capture_ns'] <= max_age * 1e9:
                    continue
                key = c['evidence_id']
                alt = rebuild(step.state, bank, bank.fuse(snapshot, now, exclude=key), frames, actor)
                if torch.equal(step.state, alt) and key not in r['visible_peer_evidence_ids']:
                    continue
                if alternatives is not None and pair and key == pair[0]:
                    alternatives[d.action_id] = (step, i, d, alt)
                # A peer's own local crop also feeds the central controller via its peer encoder.
                path = 'global_or_local' if key in r['visible_peer_evidence_ids'] else 'peer_encoder'
                q = distribution(actor(alt)[i], d)
                end = f.get('position_ned')
                approach = (
                    math.dist(r['position_ned'], c['point_ned']) - math.dist(end, c['point_ned'])
                    if end is not None
                    else None
                )
                edges.append(
                    dict(
                        evidence=key,
                        source=c['source_action_id'],
                        response=d.action_id,
                        path=path,
                        approach_m=approach,
                        **impact(p, q, d.action),
                    )
                )
    published = {c['evidence_id']: c['map_version'] for c in commits}
    evidence = {
        k: {
            'source': c['source_action_id'],
            'commit': published.get(k),
            'point': c['point_ned'],
            'label': c['label'],
            'confidence': c['confidence'],
            'range_m': math.dist(c['camera_ned'], c['point_ned']),
        }
        for k, c in detections.items()
    }
    terminal = {}
    if pair:
        a, b = [detections[k] for k in pair]
        terminal = {
            'pair': pair,
            'sources': [a['source_action_id'], b['source_action_id']],
            'gap_m': math.dist(a['point_ned'], b['point_ned']),
            'baseline_m': math.dist(a['camera_ned'], b['camera_ned']),
            'responses': [
                e['response']
                for e in edges
                if e['evidence'] == pair[0] and feedback[e['response']]['uav_id'] == b['uav_id']
            ],
        }
    return {
        'actions': actions,
        'evidence': evidence,
        'cross_uav': edges,
        'remove_all_peers': joint,
        'geometric_pair': terminal,
    }


def teacher_view(graph):
    """Compact edge tables for the decision endpoint. No environment reward, truth or success flag."""

    def compact(value):
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, list):
            return [compact(v) for v in value]
        if isinstance(value, dict):
            return {k: compact(v) for k, v in value.items()}
        return value

    fields = ['evidence', 'response', 'path', 'approach_m', 'delta', 'tv', 'best', 'alt']
    return [
        compact(
            {
                'event': 'joint_search',
                'actions': graph['actions'],
                'evidence': graph['evidence'],
                'geometric_pair': graph['geometric_pair'],
                'peer_edge_columns': fields,
                'all_peer_removal': {
                    e['action']: {'delta': e['delta'], 'tv': e['tv'], 'flip': e['best'] != e['alt']}
                    for e in graph['remove_all_peers']
                    if e['tv'] > 0
                },
                'peer_edges': [[edge[k] for k in fields] for edge in graph['cross_uav']],
                'legend': 'approach_m positive means closer. tv is total variation. best/alt are greedy '
                'action indices with/without evidence. Actions 0,1,2,3 turn 0,-90,+90,180 degrees.',
            }
        )
    ]
