"""Run the frozen policies sequentially on freshly rendered AirSim observations.

Only the initial survey and inter-trial resets use placed poses. Each selected
online leg is flown through HandoffFlight, which checks clearances before moving
and measures the pose correction before a synchronized exposure.
"""

import argparse
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from uav_search.grpo_stage6 import launch_episode, read
from uav_search.mediation_grpo import digest
from uav_search.stage9_perception import atomic
from uav_search.stage10_scene import NAMES, setup
from uav_search.stage12_task import seal
from uav_search.stage13_report import check_actor
from uav_search.stage13_scene import (
    AXES,
    BoatFinder,
    create,
    init,
    localize,
    position,
    read_mast,
    registry,
    station,
)
from uav_search.stage13_task import STATUS, WAIT, protocol, put
from uav_search.train_fleet import TURNS
from uav_search.waypoint_branch import ViewBank


def save(folder, frames, checks, tag):
    for n in NAMES:
        path = folder / f'{tag}-{n}.png'
        path.write_bytes(frames[n].png)
        if checks[n]['reused'] or digest(path) != checks[n]['fresh_digest']:
            raise ValueError('Exposure mismatch')
    torch.save(frames, folder / f'{tag}.pt')


@torch.no_grad()
def choose(actor, q, t, word):
    if t == 2:
        logits = actor.berth(actor.words[word])
    elif t == 0 and hasattr(actor, 'after'):
        rates = torch.tensor(q, dtype=torch.float32)
        logits = actor(rates[None])[0][0, 0, STATUS[word]]
    else:
        first = torch.tensor(float(t == 0))
        rates = torch.tensor(q, dtype=torch.float32)
        logits = actor.scout(actor.known[STATUS[word]], rates[t], rates[1] * (1 - t), first)
    return int(logits.argmax()), logits.softmax(-1).tolist()


async def survey(folder, f, layout, spec, axes):
    observations = {}
    for axis in axes:
        f.detector = ViewBank(f.primary_bank.base)
        leg = layout['axes']['B'].index(axis)
        poses = {n: position(layout, n, 0, 0.0) for n in NAMES}
        poses['B'] = position(layout, 'B', leg, 1.0)
        await f.write_poses(poses)
        await f.hold_heading({n: p[1] for n, p in poses.items()}, 1.25)
        frames, checks = await f.observe(0, poses, dict.fromkeys(NAMES, 0))
        save(folder, frames, checks, f'archive{axis}')
        observations[str(axis)] = dict(
            checks=checks, leg=leg, measurement=read_mast(frames['B'], layout['slots']['B'][leg], spec)
        )
    atomic(folder / 'survey.json', observations)
    return observations


async def trial(folder, f, actor, layout, spec, plan, archive, record):
    word = 0
    for key, item in archive.items():
        if record['history'] & (1 << int(key)):
            word = put(word, int(key), item['measurement']['bit'])
    f.detector = ViewBank(f.primary_bank.base)
    poses = {n: position(layout, n, 0, 0.0) for n in NAMES}
    numbers = dict.fromkeys(NAMES, 0)
    await f.write_poses(poses)
    await f.hold_heading({n: p[1] for n, p in poses.items()}, 1.5)
    frames, record['initial'] = await f.observe(0, poses, numbers)
    save(folder, frames, record['initial'], 'start')
    for t, n in enumerate('BCA'):
        action, probs = choose(actor, plan['links'], t, word)
        leg = action if t == 2 else None if action == WAIT else layout['axes'][n].index(action)
        event = dict(
            tick=t,
            uav=n,
            prior_word=word,
            action=action,
            probs=probs,
            turn_index=leg,
            turn_deg=None if leg is None else TURNS[leg],
        )
        record['steps'].append(event)
        print(folder.name, n, word, action, leg, flush=True)
        commands = dict.fromkeys(NAMES)
        if leg is not None:
            commands[n] = SimpleNamespace(action=leg)
        results, frames, violation, _ = await f.advance(frames, commands, numbers, event)
        if violation:
            record.update(result='safety', reason=violation)
            return
        event['moves'] = [move[1] for move in results]
        save(folder, frames, event['sensors'], f'step{t}')
        if any(x['blocked'] for x in event['moves']):
            record.update(result='safety', reason='blocked')
            return
        if leg is not None:
            pos, yaw = position(layout, n, leg, 4.0)
            if not (
                np.allclose(frames[n].position, pos)
                and np.isclose((frames[n].yaw_deg - yaw + 180) % 360, 180)
            ):
                raise ValueError('Reached a different leg')
        if t < 2 and action != WAIT:
            measurement = read_mast(frames[n], layout['slots'][n][leg], spec)
            sent = plan['links'][t][action] > record['uniforms'][t] and measurement['bit'] is not None
            event.update(axis=AXES[action], reading=measurement, delivered=sent)
            if sent:
                word = put(word, action, measurement['bit'])
        event['word_after'] = word
        atomic(folder / 'flight.json', record)
    result = localize(f.primary_bank.base, frames['A'], layout, spec)
    y = record['target']
    record.update(
        terminal=result, berth_correct=action == y, result='success' if result['success'][y] else 'failure'
    )


async def fly(folder, f, model, layout, spec, plan, runs):
    try:
        harbour = await init(f)
        for target in plan['targets']:
            if all(row['result'] != 'pending' for row in runs if row['target'] == target):
                continue
            await harbour.place(layout, target)
            group = folder / f'target{target}'
            group.mkdir(exist_ok=True)
            axes = [j for j in range(3) if any(row['history'] & (1 << j) for row in runs)]
            if (group / 'survey.json').exists():
                archive = read(group / 'survey.json')
            else:
                archive = await survey(group, f, layout, spec, axes)
            for record in runs:
                if record['target'] != target or record['result'] != 'pending':
                    continue
                dest = group / record['case']
                dest.mkdir()
                try:
                    await trial(dest, f, model, layout, spec, plan, archive, record)
                except Exception as exc:
                    record.update(result='error', reason=f'{type(exc).__name__}: {exc}')
                    raise
                finally:
                    atomic(dest / 'flight.json', record)
                print(target, record['case'], record['result'], flush=True)
                if record['result'] == 'safety':
                    return
    finally:
        await f.close()


def execute(root, folder, loss, resume=False):
    torch.set_num_threads(1)
    plan = protocol(root)['live']
    spec, table = registry(root)
    layout = table[plan['geometry']]
    model = check_actor(root, plan['seed'])
    actor = digest(root / str(plan['seed']) / 'actor.pt')
    task, opt = station(spec, layout)
    folder.mkdir(exist_ok=resume, parents=True)
    scenarios = [(h, plan['uniforms']) for h in plan['histories']]
    if loss:
        scenarios = [(h, protocol(root)['stress_uniforms']) for h in plan['histories'] if h != 3]
    runs = [
        dict(actor=actor, case=f'h{h}', target=y, history=h, uniforms=u, steps=[], result='pending')
        for y in plan['targets']
        for h, u in scenarios
    ]
    seal(folder / 'schedule.json', dict(runs=runs, plan=plan, loss=loss))
    if resume:
        for row in runs:
            location = folder / f'target{row["target"]}' / row['case']
            if not location.exists():
                continue
            log = location / 'flight.json'
            cached = read(log) if log.exists() else {}
            if cached.get('result') in ('safety', 'error'):
                raise RuntimeError('Inspect stopped flight before continuing')
            if cached.get('result') in ('success', 'failure'):
                if any(cached[k] != row[k] for k in ('actor', 'target', 'history', 'case', 'uniforms')):
                    raise ValueError('Different completed trial')
                row.update(cached)
            else:
                k = len(list(location.parent.glob(location.name + '-interrupted*')))
                location.rename(location.with_name(f'{location.name}-interrupted{k}'))
        if not any(row['result'] == 'pending' for row in runs):
            atomic(folder / 'flights.json', runs)
            return
    settings = setup(folder, spec, task)
    detector = BoatFinder()
    try:
        with (folder / 'simulator.log').open('a') as log, launch_episode(settings, log, spec['scene']):
            f = create(task, opt, spec, detector)
            for v in f.vehicles.values():
                v.translation_speed_mps = 1.4
            asyncio.run(fly(folder, f, model, layout, spec, plan, runs))
    finally:
        atomic(folder / 'flights.json', runs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--folder', default=None)
    p.add_argument('--loss', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    execute(
        args.root, args.root / (args.folder or ('live_loss' if args.loss else 'live')), args.loss, args.resume
    )
