"""Train the three-aircraft policies with separate mining and optimization draws.

The final and response protocols use conditional GRPO. The initial pilot's
control-variate update remains available solely to reproduce its archived run.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from uav_search import stage13_conditional, stage13_response
from uav_search.mediation_grpo import digest
from uav_search.stage12_task import seal
from uav_search.stage13_belief import load_scores, propose
from uav_search.stage13_credit import verify
from uav_search.stage13_jev import mine, pilots
from uav_search.stage13_task import HarbourGraph, Team, action_path, training_batch


def group_credit(reward):
    """Leave one's own outcome out. A fixed scale avoids action-dependent denominators."""
    n = reward.shape[-1]
    if n < 2:
        raise ValueError('At least two draws')
    return (reward - reward.mean(-1)[..., None]) * n / (n - 1)


def clipped(ratio, advantage, epsilon):
    return torch.minimum(ratio * advantage, ratio.clamp(1 - epsilon, 1 + epsilon) * advantage)


def surrogate(cur, old, actions, adv, control, epsilon):
    """Residual and exact finite-action compensator. The old policy and control are fixed."""
    ratio = cur / old.clamp_min(1e-20)
    centered = control - (old * control).sum(-1, keepdim=True)

    def take(tensor):
        return tensor.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    residual = clipped(take(ratio), adv - take(centered), epsilon)
    exact = (old * clipped(ratio, centered, epsilon)).sum(-1)
    return residual + exact


def tensors(paths, old, control, spec):
    shape = paths['b'].shape
    indices = [np.arange(m).reshape([m if i == j else 1 for j in range(3)]) for i, m in enumerate(shape)]
    i, h, _ = indices
    s, a = old.scout, old.berth
    previous = np.stack([s[i, 0, paths['initial']], s[i, 1, paths['ack']], a[paths['word']]], -2)
    corrections = np.stack(
        [control[i, h, np.zeros_like(paths['b'])], control[i, h, 1 + paths['rb']], np.zeros((*shape, 4))], -2
    )
    actions = np.stack([paths[n] for n in ['b', 'c', 'a']], -1)
    adv = group_credit(paths['utility'])

    def cast(v):
        return torch.tensor(v, dtype=torch.float32)

    return (
        torch.tensor(i),
        torch.tensor(paths['initial']),
        torch.tensor(paths['ack']),
        torch.tensor(paths['word']),
        cast(previous),
        torch.tensor(actions),
        cast(adv[..., None] / spec['temperature']),
        cast(corrections * (spec['control_weight'] / spec['temperature'])),
    )


def optimize(actor, optimizer, batch, paths, old, control, spec):
    i, start, ack, word, prior, actions, adv, c = tensors(paths, old, control, spec)
    rates = torch.tensor(batch.q, dtype=torch.float32)
    for _ in range(spec['epochs']):
        logits, berth = actor(rates)
        now = torch.stack([logits[i, 0, start], logits[i, 1, ack], berth[word]], -2)
        lp = now.log_softmax(-1)
        prob = lp.exp()
        objective = surrogate(prob, prior, actions, adv, c, spec['clip'])
        entropy = -(prob * lp).sum(-1)
        loss = -(objective + spec['entropy'] * entropy).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        active = c.abs().sum(-1) > 1e-8
        flat = adv.abs().amax(-2, keepdim=True) < 1e-7
        zero = flat.expand_as(active)
        centered = c - (c * prior).sum(-1, keepdim=True)
        selected = centered.gather(-1, actions.unsqueeze(-1)).squeeze(-1).abs() > 1e-7
    return dict(
        utility=float(paths['utility'].mean()),
        hit=float(paths['success'].mean()),
        route=float((paths['a'] == paths['target']).mean()),
        legs=float((paths['b'] != 3).mean() + (paths['c'] != 3).mean()),
        entropy=float(entropy.detach().mean()),
        active=int(active.sum()),
        corrected=int(selected.sum()),
        flat_positions=int(zero.sum()),
        flat_active=int((zero & active).sum()),
    )


def trace_arrays(paths, old, c):
    kept = {k: v.astype(np.int8) for k, v in paths.items() if k not in ('utility', 'success')}
    return dict(**kept, scout=old.scout, berth=old.berth, control=c)


def export(folder, logs, traces, audit):
    raw = json.dumps(logs, allow_nan=False, separators=(',', ':'), sort_keys=True).encode()
    archive = folder / 'credit.json.gz'
    sampled = folder / 'rollouts.npz'
    if audit:
        if gzip.decompress(archive.read_bytes()) != raw:
            raise ValueError(f'Credit replay failed {folder}')
        with np.load(sampled) as f:
            for k in traces[0]:
                if not np.array_equal(f[k], np.stack([v[k] for v in traces])):
                    raise ValueError(f'Off-policy or changed rollout at {folder} {k}')
        return
    archive.write_bytes(gzip.compress(raw, mtime=0))
    np.savez_compressed(sampled, **{k: np.stack([v[k] for v in traces]) for k in traces[0]})


def train(root, env, seed, audit=False):
    spec = env.spec
    torch.manual_seed(seed)
    continuation = 'continuation' in spec
    actor = stage13_response.initialize(root, seed) if continuation else Team()
    optimizer = torch.optim.Adam(actor.parameters(), lr=spec['lr'])
    # Do not reuse pilot draws for score-function updates.
    offset = 311_000 if continuation else 0
    plan_rng, probe_rng, train_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed + offset).spawn(3)
    ]
    folder = root / str(seed)
    chosen, verified = Counter(), Counter()
    stats = []
    raw = load_scores(root) if spec.get('estimator') == 'conditional' else None
    for w in range(spec['windows']):
        dest = folder / f'window{w:02}'
        batch = stage13_response.pairs(env, plan_rng) if continuation else training_batch(env, plan_rng)
        pilot_policy = actor.freeze(batch)
        items = pilots(env, batch, pilot_policy, probe_rng)
        if raw is not None:
            nominations = propose(dest, batch, items, pilot_policy, raw, spec, offline=audit)
        else:
            nominations = mine(dest, batch, items, offline=audit)
        offsets = train_rng.integers(4, size=(len(batch), 1, 1))
        logs = []
        traces = []
        for t in range(spec['rounds_per_window']):
            old = actor.freeze(batch)
            # Revalue the selected paths under the *current* old policy.
            control, details = verify(env, batch, old, items, nominations)
            labels = np.broadcast_to((offsets + t) % 4, (len(batch), 2, spec['group']))
            paths = action_path(env, batch, old, labels, train_rng)
            if raw is not None:
                result, archive = stage13_conditional.optimize(
                    actor, optimizer, env, batch, paths, old, details
                )
            else:
                result = optimize(actor, optimizer, batch, paths, old, control, spec)
                archive = {}
            for entry in details:
                chosen.update(entry['chosen'])
                verified.update(entry['verified'].keys())
            stats.append(dict(window=w, step=t, **result))
            traces.append(dict(**trace_arrays(paths, old, control), **archive))
            logs.append(details)
        export(dest, logs, traces, audit)
        tail = stats[-spec['rounds_per_window'] :]
        print(
            'audit' if audit else 'train',
            seed,
            w,
            {
                k: round(float(np.mean([r[k] for r in tail])), 4)
                for k in ['utility', 'hit', 'route', 'legs', 'active']
            },
            flush=True,
        )
    path = folder / 'actor.pt'
    if audit:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if not all(torch.equal(v, saved[k]) for k, v in actor.state_dict().items()):
            raise ValueError('Different parameters')
    elif not path.exists():
        temp = path.with_suffix('.tmp')
        torch.save(actor.state_dict(), temp)
        temp.replace(path)
    else:
        previous = torch.load(path, map_location='cpu', weights_only=True)
        if any(not torch.equal(v, previous[k]) for k, v in actor.state_dict().items()):
            raise ValueError('Refusing to replace a different trained policy')
    info = dict(
        seed=seed,
        rounds=len(stats),
        trajectories=len(stats) * spec['pairs'] * 2 * spec['group'],
        probes=spec['windows'] * spec['pairs'],
        chosen=dict(chosen),
        verified=dict(verified),
        steps=stats,
        check=hashlib.sha256(b''.join(v.numpy().tobytes() for v in actor.state_dict().values())).hexdigest(),
    )
    seal(folder / 'training.json', info)
    return digest(path)


def run(root, audit):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = HarbourGraph(root, 'train')
    seal(
        root / 'training-inputs.json',
        dict(
            sources=env.sources,
            scenario=digest(root / 'geometry.json'),
            config=digest(root / 'protocol.json'),
            **(dict(parent=digest(root / 'parent.json')) if 'continuation' in env.spec else {}),
            **(
                dict(teacher=digest(root / 'teacher.json'))
                if env.spec.get('estimator') == 'conditional'
                else {}
            ),
        ),
    )
    weights = {}
    for s in env.spec['seeds']:
        weights[str(s)] = train(root, env, s, audit)
    manifest = {
        str(path.relative_to(root)): digest(path)
        for s in weights
        for path in (root / s).glob('window*/*')
        if path.is_file()
    }
    seal(
        root / 'frozen.json',
        dict(weights=weights, inputs=digest(root / 'training-inputs.json'), traces=manifest),
    )
    if audit:
        seal(root / 'replay.json', dict(actors=weights, files=len(manifest), exact=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--audit', action='store_true')
    args = p.parse_args()
    run(args.root, args.audit)
