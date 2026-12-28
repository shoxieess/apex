"""Continue the map-credit actor with differentiable evidence removal, no visual verifier."""

import argparse
import hashlib
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from uav_search import config
from uav_search.chain_credit import ChainTeacher, teacher_view, trace
from uav_search.fleet_grpo import FleetGRPO
from uav_search.grpo_stage2 import Study, read, write_json
from uav_search.train_fleet import TURNS
from uav_search.train_grpo import score_group


class DirectionalGRPO(FleetGRPO):
    def __init__(self, task, seed, lr):
        super().__init__(task, seed)
        # Zero makes the starting policy identical to the parent, including all logits.
        self.gain = nn.Parameter(torch.zeros(()))
        self.optimizer.add_param_group({'params': [self.gain], 'lr': lr})

    @staticmethod
    def peer_direction(name, frame, global_clues):
        # Use only map winners already visible to the actor. No target reference or hindsight.
        values = torch.zeros(4)
        for c in global_clues:
            if c['uav_id'] == name:
                continue
            x, y = c['point_ned'][:2]
            bearing = math.atan2(y - frame.position[1], x - frame.position[0])
            agreement = [math.cos(bearing - math.radians(frame.yaw_deg + t)) for t in TURNS]
            values = torch.maximum(values, c['confidence'] * torch.tensor(agreement))
        return values

    def forward(self, state):
        return super().forward(state[:, :309]) + self.gain * state[:, 309:]


def initial_actor(task, seed, spec):
    actor = DirectionalGRPO(task, seed, spec['direction_lr'])
    path = config.ROOT / spec['continuation'] / str(seed) / 'chain' / 'actor.pt'
    actor.load_state_dict(dict(torch.load(path, weights_only=True), gain=torch.zeros(())))
    return actor


def grounding_support(events, pair, options):
    """Leave an entire source action out of the recorded final pairing buffer."""
    if not pair:
        return {}
    active = {}
    final = next(e['sim_tick'] for e in events if e['event'] == 'cross_uav_grounding')
    for e in events:
        if e['event'] == 'map_commit' and e['committed_tick'] < final:
            active[(e['uav_id'], *e['cell'])] = e
    pairs = []
    for e in events:
        if e['event'] != 'action_feedback' or e['sim_tick'] != final:
            continue
        for b in e.get('detections', []):
            for a in active.values():
                if (
                    a['uav_id'] != b['uav_id']
                    and 0 <= b['capture_ns'] - a['capture_ns'] <= options.candidate_max_age_s * 1e9
                    and math.dist(a['camera_ned'], b['camera_ned']) >= options.review_baseline_m
                    and math.dist(a['point_ned'], b['point_ned']) <= options.candidate_match_m
                ):
                    pairs.append((a, b))
    if not pairs or [c['evidence_id'] for c in pairs[0]] != pair['pair']:
        raise ValueError('Geometric replay mismatch')

    def midpoint(ab):
        return [(x + y) / 2 for x, y in zip(ab[0]['point_ned'], ab[1]['point_ned'])]

    return {
        key: sum(
            all(c['source_action_id'] != key for c in ab)
            and math.dist(midpoint(ab), midpoint(pairs[0])) <= options.candidate_match_m
            for ab in pairs
        )
        for key in pair['sources']
    }


class Credit:
    """Signed action advantages and a teacher-weighted preference for the supported response."""

    def __init__(self, batch, graphs, alternatives, scores, spec):
        self.terms, self.links, self.records = {}, [], []
        self.weight = spec['dependency_weight']
        center = sum(scores.values()) / len(scores)
        for ep, g, alts in zip(batch, graphs, alternatives, strict=True):
            pair = g['geometric_pair']
            correct = ep.result['correct_localization']
            ids = {a['id']: a for a in g['actions']}
            sources = pair.get('sources', [])
            source = sources[0] if sources else None
            for key, a in ids.items():
                if key not in scores:
                    continue
                score = scores[key]
                response = key in pair.get('responses', [])
                direct = key in sources
                # Ground truth is used by the trainer only after the teacher has returned.
                term = score - center
                if direct and not correct:
                    term = -score
                self.terms[key] = spec['teacher_weight'] * term
                signal = 0.0
                if response and not a['forced'] and not a['blocked'] and source in scores:
                    step, i, d, alt = alts[key]
                    gap = ids[sources[1]]['tick'] - a['tick']
                    # Downweight links when alternative views still ground the same point.
                    support = 1 / (1 + pair['alternatives_without_action'][source])
                    signal = scores[source] * score * spec['discount'] ** gap * support
                    if not correct:
                        signal = -signal
                    if signal and not torch.equal(step.state, alt):
                        self.links.append((step, i, d, alt, signal))
                    else:
                        signal = 0.0
                self.records.append(
                    {
                        'action': key,
                        'score': score,
                        'term': self.terms[key],
                        'correct': correct,
                        'source': source,
                        'direct': direct,
                        'response': response,
                        'dependency': signal,
                    }
                )

    def loss(self, actor, predictions):
        losses = []
        for step, i, d, alt, signal in self.links:
            mask = torch.as_tensor(d.mask)

            def logp(logits, i=i, mask=mask, d=d):
                return logits[i].masked_fill(~mask, -torch.inf).log_softmax(-1)[d.action]

            gap = logp(predictions[id(step)]) - logp(actor(alt))
            losses.append(abs(signal) * F.softplus(-math.copysign(1, signal) * gap))
        return self.weight * torch.stack(losses).mean()


class DependencyTeacher(ChainTeacher):
    question = ChainTeacher.question + (
        ' alternatives_without_action counts other pairs supporting the same point after dropping each source '
        'action in the final buffer. Trace the ordered responses to that source. Identify helpful intermediate '
        'moves from the approach and follow-up even if the current policy has weak dependence. '
        'Distinguish a potentially useful response from proven policy dependence.'
    )


def build(actor, task, options, ep):
    alts = {}
    graph = trace(actor, task, options.candidate_max_age_s, ep, alternatives=alts)
    pair = graph['geometric_pair']
    if pair:
        pair['alternatives_without_action'] = grounding_support(ep.timeline, pair, options)
    return graph, alts


def run_seed(study, seed, teacher):
    spec = study.spec
    base = study.root / str(seed)
    run = base / 'chain'
    run.mkdir(exist_ok=True, parents=True)
    actor = initial_actor(study.task, seed, spec)
    for v in range(spec['rounds']):
        checkpoint = run / f'round-{v}.pt'
        if checkpoint.exists():
            saved = torch.load(checkpoint, weights_only=True)
            actor.load_state_dict(saved['actor'])
            actor.optimizer.load_state_dict(saved['optimizer'])
            continue
        group = base / 'initial' if v == 0 else run / f'group-{v}'
        batch, graphs, alts, views = [], [], [], []
        for i in range(spec['group_size']):
            folder = group / f'g{v}-e{i}'
            ep = study.collect(
                actor, study.task, folder, seed * 100 + 50 + v, 2000000 + seed * 100 + v * 10 + i, v
            )
            graph, alt = build(actor, study.task, study.options, ep)
            write_json(folder / 'chain.json', graph)
            batch.append(ep)
            graphs.append(graph)
            alts.append(alt)
            views.append(replace(ep, timeline=teacher_view(graph)))
        expected = {
            d.action_id
            for ep in batch
            for step in ep.steps
            for name, d in step.decisions.items()
            if d is not None and step.feedback[name]['teacher_eligible']
        }
        for attempt in range(3):
            scores = score_group(teacher, views, study.task.description, run, v)
            if scores.keys() == expected and len(scores) >= 4:
                break
            if attempt == 2:
                raise RuntimeError('Incomplete teacher scores')
            time.sleep(5)
        credit = Credit(batch, graphs, alts, scores, spec)
        stats = actor.update(batch, scores, spec['teacher_weight'], spec['seconds'], credit=credit)
        stats.update(gain=actor.gain.item(), links=len(credit.links))
        write_json(run / f'credit-{v}.json', credit.records)
        write_json(run / f'update-{v}.json', stats)
        torch.save(
            {'actor': actor.state_dict(), 'optimizer': actor.optimizer.state_dict()},
            checkpoint.with_suffix('.tmp'),
        )
        checkpoint.with_suffix('.tmp').replace(checkpoint)
        print(seed, v, stats, flush=True)
    torch.save(actor.state_dict(), run / 'actor.pt')
    for index, (name, task) in enumerate(study.held_out.items()):
        final = DirectionalGRPO(task, seed, spec['direction_lr'])
        final.load_state_dict(actor.state_dict())
        final.eval()
        folder = run / 'eval' / name
        ep = study.collect(final, task, folder, 900000 + index, 0, spec['rounds'], True)
        graph, _ = build(final, task, study.options, ep)
        write_json(folder / 'chain.json', graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, default=config.ROOT / 'configs/grpo_stage5.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    spec = read(args.spec)
    if spec.get('verified') or not spec.get('chain'):
        raise ValueError('Requires detector-only chain study')
    spec['parent_sha256'] = {
        str(s): hashlib.sha256(
            (config.ROOT / spec['continuation'] / str(s) / 'chain' / 'actor.pt').read_bytes()
        ).hexdigest()
        for s in spec['seeds']
    }
    study = Study(args.output, spec)
    teacher = DependencyTeacher(timeout=30.0)
    try:
        for seed in spec['seeds']:
            run_seed(study, seed, teacher)
    finally:
        teacher.close()


if __name__ == '__main__':
    main()
