"""Train a three-UAV policy using on-policy GRPO and verified conditional preferences."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from uav_search import config
from uav_search.fleet_mappo import BailianDecisionTeacher
from uav_search.grpo_stage6 import read
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage10_credit import QUESTION, mine, verify
from uav_search.stage10_policy import (
    Controller,
    Rollouts,
    World,
    evaluate,
    initial,
    load_actor,
    starts,
)
from uav_search.stage10_scene import protocol


def source_hashes(root, split):
    return [digest(root / split / f'{i:02}.json') for i in range(64)]


def wait_for(root, split):
    deadline = time.monotonic() + 2400
    while not all((root / split / f'{i:02}.json').exists() for i in range(64)):
        if time.monotonic() > deadline:
            raise TimeoutError(split)
        time.sleep(3)


def group_adv(rewards, size):
    x = np.asarray(rewards).reshape(-1, size)
    return ((x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-6)).ravel()


def collect(engine, spec, iteration, rng):
    seed = spec['seed'] + iteration * 137
    episodes = []
    for pose in starts(seed, spec['groups'], engine.world):
        for _ in range(spec['group_size']):
            episodes.append(engine.play(initial(pose), rng))
    return episodes


def describe_runs(episodes):
    return [
        dict(
            **outcome,
            start=steps[0][0].poses,
            actions=[acts for _, acts, _ in steps],
            views=[post.poses for _, _, post in steps],
        )
        for steps, outcome in episodes
    ]


def tensor(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32)


def make_batch(engine, episodes, verified, spec):
    team = group_adv([result['reward'] for _, result in episodes], spec['group_size'])
    rows, actions, old, adv = [], [], [], []
    for n, (steps, _) in enumerate(episodes):
        for state, acts, _ in steps:
            rows.extend(engine.world.features(state))
            actions.extend(acts)
            old.extend(engine.policy(state)[0][np.arange(3), acts])
            adv.extend([team[n]] * 3)
    extras = np.zeros(len(adv))
    for record, _ in verified:
        edge = record['edge']
        offset = sum(len(ep[0]) for ep in episodes[: edge['episode']]) + edge['tick']
        full = record['conditions'][0]
        extras[3 * offset + edge['s']] += full['credit']
        sample = full['samples'][0]
        # Receiver action evaluated against its own frozen four-step response distribution.
        value = sample['q'][full['response']] - sample['value']
        extras[3 * (offset + 1) + edge['r']] += value * min(1, abs(full['g']) * 10)
    return tensor(rows), torch.tensor(actions), tensor(old), tensor(adv + spec['credit_weight'] * extras)


def auxiliary(model, verified):
    if not verified:
        zero = next(model.parameters()).sum() * 0
        return zero, zero, zero, zero, {}
    x = tensor([states for _, states in verified])
    # edge x history x (sender, recipient with/without/replaced) x action
    logits, can = model(x)
    q = tensor([[[a['q'] for a in h['samples']] for h in rec['conditions']] for rec, _ in verified])
    valid = x[:, :, 1:, :, 0]
    forecast = (
        F.binary_cross_entropy_with_logits(can[:, :, 1:], q, reduction='none') * valid
    ).sum() / valid.sum()
    # Receiver improvement term, using all legal actions and all three message variants.
    probs = logits[:, :, 1:].softmax(-1)
    response = -(probs * q).sum(-1).mean()
    sender = []
    interaction = []
    margins = []
    for i, (rec, _) in enumerate(verified):
        e = rec['edge']
        gaps = logits[i, :, 0, e['a']] - logits[i, :, 0, e['alt']]
        for j, h in enumerate(rec['conditions']):
            if h['credit']:
                pref = np.sign(h['credit']) * gaps[j]
                margins.append(pref.detach().item())
                sender.append(min(1.0, abs(h['credit']) * 5) * F.softplus(-pref))
        # Teach a conditional change of action preference only if the net team
        # contrast and the message-only contrast agree about its direction.
        change = rec['interaction']
        if abs(change) > 1e-5 and change * rec['net_interaction'] > 0:
            interaction.append(
                min(1.0, abs(change) * 10) * F.softplus(-np.sign(change) * (gaps[1] - gaps[0]))
            )
    zero = response * 0
    return (
        torch.stack(sender).mean() if sender else zero,
        response,
        forecast,
        torch.stack(interaction).mean() if interaction else zero,
        dict(
            sender_terms=len(sender),
            interaction_terms=len(interaction),
            mean_margin=float(np.mean(margins)) if margins else None,
            receiver_value=-response.detach().item(),
        ),
    )


def update(model, opt, batch, verified, spec):
    x, a, old, adv = batch
    history = []
    for epoch in range(spec['epochs']):
        logits, _ = model(x)
        p = logits.softmax(-1)
        ratio = p[torch.arange(len(a)), a] / old
        if epoch == 0 and (ratio - 1).abs().max() > 1e-4:
            raise ValueError('Unreplayable old probabilities')
        grpo = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        entropy = -(p * logits.log_softmax(-1)).sum(-1).mean()
        provider, receiver, forecast, interaction, stats = auxiliary(model, verified)
        loss = (
            grpo
            - 0.01 * entropy
            + spec['preference_weight'] * (provider + receiver + 0.5 * interaction)
            + 0.2 * forecast
        )
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        history.append(
            dict(
                loss=loss.item(),
                grpo=grpo.item(),
                provider=provider.item(),
                receiver=receiver.item(),
                conditional=interaction.item(),
                forecast=forecast.item(),
                grad=norm.item(),
                **stats,
            )
        )
    with torch.no_grad():
        after = auxiliary(model, verified)[-1]
    return dict(epochs=history, after=after)


def save(path, data):
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def compute_round(root, model, opt, world, i, teacher):
    spec = world.spec
    rng = np.random.default_rng(spec['seed'] + i)
    folder = root / f'round-{i:02}'
    folder.mkdir(exist_ok=True)
    engine = Rollouts(world, model)
    episodes = collect(engine, spec, i, rng)
    pool, selected = mine(engine, episodes, spec, folder, teacher, rng)
    verified = [verify(engine, c, episodes[c.episode], spec, rng) for c in selected]
    batch = make_batch(engine, episodes, verified, spec)
    stats = update(model, opt, batch, verified, spec)
    engine.policy.cache_clear()
    world.features.cache_clear()
    return dict(
        iteration=i,
        runs=describe_runs(episodes),
        pool=[vars(c) for c in pool],
        verified=[rec for rec, _ in verified],
        stats=stats,
        actions=len(batch[1]),
    )


def train(root, audit=False, focus=False):
    base = root
    spec = protocol(base)
    if focus:
        root = base / 'focus'
        root.mkdir(exist_ok=True)
        settings = read(config.ROOT / 'configs/grpo_stage10_focus.json')
        if not (root / 'protocol.json').exists():
            atomic(root / 'protocol.json', {**spec, **settings})
        spec = {**spec, **settings}
        if read(root / 'protocol.json') != spec:
            raise ValueError('Continuation parameters changed')
    torch.manual_seed(spec['seed'])
    world = World(base, spec, 'train')
    model = Controller()
    opt = torch.optim.Adam(model.parameters(), lr=spec['policy_lr'])
    teacher = None
    manifest = dict(
        protocol=digest(root / 'protocol.json'), train=source_hashes(base, 'train'), question=QUESTION
    )
    if focus:
        previous = read(base / 'frozen.json')
        manifest['parent'] = digest(base / 'actor.pt')
        if previous['actor'] != manifest['parent'] or previous['train'] != manifest['train']:
            raise ValueError('Parent training data changed')
        model.load_state_dict(load_actor(base / 'actor.pt').state_dict())
    if not audit:
        teacher = BailianDecisionTeacher()
        teacher.question = QUESTION
    results = []
    try:
        for i in range(spec['rounds']):
            folder = root / f'round-{i:02}'
            ckpt = folder / 'checkpoint.pt'
            if ckpt.exists() and not audit:
                last = torch.load(ckpt, weights_only=True)
                if manifest != last['manifest']:
                    raise ValueError('Resume data mismatch')
                model.load_state_dict(last['model'])
                opt.load_state_dict(last['optimizer'])
                info = read(folder / 'update.json')
            else:
                info = compute_round(root, model, opt, world, i, teacher)
                if audit:
                    previous = torch.load(ckpt, weights_only=True)
                    import json

                    if (
                        previous['manifest'] != manifest
                        or json.loads(json.dumps(info)) != read(folder / 'update.json')
                        or not all(
                            torch.equal(v, previous['model'][k]) for k, v in model.state_dict().items()
                        )
                    ):
                        raise ValueError(f'Failed replay at round {i}')
                else:
                    atomic(folder / 'update.json', info)
                    save(ckpt, dict(model=model.state_dict(), optimizer=opt.state_dict(), manifest=manifest))
            counts = {
                out: sum(v['result'] == out for v in info['runs']) for out in ('correct', 'wrong', 'timeout')
            }
            log = dict(
                round=i,
                **counts,
                actions=info['actions'],
                proposals=len(info['pool']),
                verified=len(info['verified']),
                **info['stats']['after'],
            )
            print(log, flush=True)
            results.append(log)
    finally:
        if teacher is not None:
            teacher.close()
    if audit:
        if results != read(root / 'training.json') or not all(
            torch.equal(v, load_actor(root / 'actor.pt').state_dict()[k])
            for k, v in model.state_dict().items()
        ):
            raise ValueError('Frozen weights mismatch')
        print('All rounds and frozen weights reproduced')
    else:
        atomic(root / 'training.json', results)
        if not (root / 'actor.pt').exists():
            save(root / 'actor.pt', model.state_dict())
        elif not all(
            torch.equal(v, load_actor(root / 'actor.pt').state_dict()[k])
            for k, v in model.state_dict().items()
        ):
            raise ValueError('Conflicting frozen policy')
        atomic(root / 'frozen.json', dict(**manifest, actor=digest(root / 'actor.pt')))


def test(base):
    protocol(base)
    root = base / 'focus'
    spec = read(root / 'protocol.json')
    manifest = read(root / 'frozen.json')
    if (
        digest(root / 'actor.pt') != manifest['actor']
        or digest(root / 'protocol.json') != manifest['protocol']
    ):
        raise ValueError('Not the frozen run')
    world = World(base, spec, 'test')
    model = load_actor(root / 'actor.pt')
    runs = evaluate(world, model, starts(spec['test_seed'], spec['test_starts'], world))
    data = dict(actor=manifest['actor'], test=source_hashes(base, 'test'), runs=runs)
    atomic(root / 'evaluation.json', data)
    print({v: sum(r['result'] == v for r in runs) for v in ('correct', 'wrong', 'timeout')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--phase', choices=['train', 'focus', 'test', 'audit', 'replay'], required=True)
    parser.add_argument('--wait', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.wait:
        wait_for(args.root, 'test' if args.phase == 'test' else 'train')
    if args.phase == 'test':
        test(args.root)
    else:
        train(args.root, args.phase in ('audit', 'replay'), args.phase in ('focus', 'replay'))
