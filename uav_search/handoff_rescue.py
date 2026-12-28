"""Test all legal provider alternatives for response-sensitive successes and restore the map evidence."""

import argparse
import asyncio
import copy
import os
from pathlib import Path

import torch

from uav_search.action_branch import Fork, fingerprint
from uav_search.apex_branch_map import ApexInference
from uav_search.branch_audit import check, dump, suffix
from uav_search.grpo_stage6 import valid_pair
from uav_search.grpo_stage7 import (
    initial_actor,
    launch_episode,
    load_episode,
    outcome,
    read,
    same_path,
    scenario,
    utility,
    write_json,
)
from uav_search.waypoint_branch import ViewBank, WaypointFlight


def selected(meta):
    t = meta['trial']
    return bool(
        t
        and t['valid']
        and t['flip']
        and t['receiver']['effect'] > 0
        and meta['confirmation']['uav'] == t['receiver']['uav']
    )


def restore_view(memory, original, key):
    """Swap one semantic layer. Preserve geometry, time, poses, and every other observation."""
    saved = [x for x in original.views if x[0] == key]
    if len(saved) != 1 or sum(x[0] == key for x in memory.views) != 1:
        raise ValueError('Missing or ambiguous source layer')
    restored = copy.copy(memory)
    restored.views = [saved[0] if x[0] == key else x for x in memory.views]
    return restored


class RescueFlight(WaypointFlight):
    watch = None
    pending = None
    response = None

    def decide(self, frames, memory, clock, tick, exclude=None):
        result = super().decide(frames, memory, clock, tick, exclude)
        if self.watch and tick == self.watch['receiver']['tick']:
            self.pending = (frames, copy.deepcopy(memory), clock, tick, result[0], result[1])
        return result

    async def advance(self, frames, ds, numbers, event):
        if self.pending:
            self.response = Fork(await self.kinematics(), self.pending[0], dict(numbers), *self.pending[1:])
            self.pending = None
        return await super().advance(frames, ds, numbers, event)

    def rescue_decision(self, t, original):
        f = self.response
        recovered = restore_view(f.memory, original.memory, t['sender']['key'])
        state, ds, _, _ = self.decide(f.frames, recovered, f.elapsed, f.tick)
        r = t['receiver']
        return {
            'restored': ds[r['uav']].action,
            'original_hash': fingerprint(f.state),
            'restored_hash': fingerprint(state),
        }


def action(ep, n, t):
    return next((a for e in ep.timeline if e['tick'] == t for a in e['actions'] if a['uav'] == n), None)


def same_prefix(main, changed, s, r):
    for t in range(s['tick'], r['tick']):
        x = action(main, r['uav'], t)
        y = action(changed, r['uav'], t)
        if not y or any(x[k] != y[k] for k in ['action', 'xyz', 'end', 'yaw', 'blocked']):
            return False
    return True


async def repeat(flight, folder, dest, spec):
    main = load_episode(folder)
    meta = main.result
    t = meta['trial']
    s, r = t['sender'], t['receiver']
    forks = torch.load(folder / 'forks.pt', weights_only=False)
    saved = torch.load(folder / 'paired.pt', weights_only=False)
    flight.sample_seed = meta['sample_seed']
    flight.greedy = False
    flight.ep_id = folder.name
    bank = flight.primary_bank
    bank.frames, bank.responses, bank.segments = saved['views']

    async def fly(label, fork, change=None):
        ep = await flight.fly(None, fork, change)
        write_json(dest / f'{label}.json', {'metrics': ep.result, 'timeline': ep.timeline})
        print(dest, label, outcome(ep.result), ep.result['ticks'], flush=True)
        return ep

    try:
        await flight.both('start')
        for n, v in flight.vehicles.items():
            await flight.platform.call(n, v.client.simSetCameraFov, '0', 90, v.name)
            v.fov['0'] = await flight.platform.call(
                n, lambda v=v: v.client.simGetCameraInfo('0', vehicle_name=v.name).fov
            )
        await flight.both('hover')
        await flight.pause(True)
        ctl = await fly('control', forks['sender'])
        rctl = await fly('response_control', forks['receiver'])
        receiver = await fly('response', forks['receiver'], (r['uav'], r['alternative']))
        matched = same_path(main, ctl, s['tick']) and same_path(main, rctl, r['tick'])
        reffect = utility(main.result, spec) - utility(receiver.result, spec)
        supported = (
            matched
            and not receiver.result['safety_violation']
            and reffect > 0
            and not action(receiver, r['uav'], r['tick'])['blocked']
        )
        rows = []
        for alt in action(main, s['uav'], s['tick'])['legal']:
            if alt == s['original']:
                continue
            flight.response = None
            flight.watch = t
            changed = await fly(f'sender_{alt}', forks['sender'], (s['uav'], alt))
            flight.watch = None
            seffect = utility(main.result, spec) - utility(changed.result, spec)
            ok = bool(
                matched
                and not changed.result['safety_violation']
                and not action(changed, s['uav'], s['tick'])['blocked']
            )
            a = action(changed, r['uav'], r['tick'])
            row = {
                'alternative': alt,
                'original_test': alt == s['alternative'],
                'valid': ok,
                'matched': matched,
                'response_supported': bool(supported),
                'receiver_effect': reffect,
                'sender_effect': seffect if ok else 0.0,
                'changed': outcome(changed.result),
                'ticks': changed.result['ticks'],
                'same_prefix': same_prefix(main, changed, s, r),
                'response': a['action'] if a else None,
                'verified': False,
            }
            if a:
                row.update(flight.rescue_decision(t, forks['receiver']))
                if (
                    row['same_prefix']
                    and ok
                    and supported
                    and not a['blocked']
                    and seffect > 0
                    and a['action'] == t['withdrawn_action']
                    and row['restored'] == r['original']
                ):
                    torch.save(flight.response, dest / f'rescue_{alt}.pt')
                    # Only the recipient gets the restored semantic layer for one
                    # decision. All later decisions use the intervened world and map.
                    rescue = await fly(f'rescue_{alt}', flight.response, (r['uav'], row['restored']))
                    row.update(rescue=outcome(rescue.result), rescue_ticks=rescue.result['ticks'])
                    row['verified'] = bool(
                        rescue.result['correct_localization']
                        and rescue.result['confirmation']['uav'] == r['uav']
                        and not action(rescue, r['uav'], r['tick'])['blocked']
                        and utility(rescue.result, spec) > utility(changed.result, spec)
                    )
            rows.append(row)
        flight.detector = ViewBank(bank.base)
        fresh = await fly('fresh', forks['sender'])
        return {
            'rows': rows,
            'fresh': outcome(fresh.result),
            'fresh_match': valid_pair(main, fresh, fresh),
            'original_fresh_match': t['fresh_match'],
        }
    finally:
        await flight.close()


def check_supplement(folder, data, spec):
    main = load_episode(folder)
    t = main.result['trial']
    s, r = t['sender'], t['receiver']
    dest = folder / 'rescue'

    def read_arm(label, role, replacement=None):
        ep = suffix(dest, label)
        first = ep.timeline[0]
        start = main.timeline[role['tick']]
        expected = {a['uav']: a['action'] for a in start['actions']}
        if replacement is not None:
            expected[role['uav']] = replacement
        check(
            first['input_hash'] == start['input_hash']
            and first['tick'] == start['tick']
            and ep.result['restore_error'] <= 1e-5
            and {a['uav']: a['action'] for a in first['actions']} == expected,
            dest,
        )
        return ep

    fresh = read_arm('fresh', s)
    check(
        outcome(fresh.result) == data['fresh'] and data['fresh_match'] == valid_pair(main, fresh, fresh), dest
    )
    matched = same_path(main, read_arm('control', s), s['tick']) and same_path(
        main, read_arm('response_control', r), r['tick']
    )
    receiver = read_arm('response', r, r['alternative'])
    effect = utility(main.result, spec) - utility(receiver.result, spec)
    for row in data['rows']:
        changed = read_arm(f'sender_{row["alternative"]}', s, row['alternative'])
        response = action(changed, r['uav'], r['tick'])
        check(row['response'] == (response['action'] if response else None), dest)
        check(
            row['matched'] == matched
            and row['receiver_effect'] == effect
            and row['same_prefix'] == same_prefix(main, changed, s, r)
            and row['changed'] == outcome(changed.result),
            dest,
        )
        if row['valid']:
            check(row['sender_effect'] == utility(main.result, spec) - utility(changed.result, spec), dest)
        if row['verified']:
            rescue = suffix(dest, f'rescue_{row["alternative"]}')
            check(
                row['same_prefix']
                and row['response'] == t['withdrawn_action']
                and row['restored'] == r['original']
                and row['response_supported']
                and row['sender_effect'] > 0
                and rescue.result['correct_localization']
                and rescue.result['confirmation']['uav'] == r['uav']
                and utility(rescue.result, spec) > utility(changed.result, spec),
                dest,
            )


def run(root, report_only=False):
    spec = read(root / 'manifest.json')['spec']
    detector = None
    rows = []
    for folder in sorted(p.parent for p in root.glob('*/group-*/g*/metrics.json')):
        if not selected(read(folder / 'metrics.json')):
            continue
        dest = folder / 'rescue'
        dest.mkdir(exist_ok=True)
        seed = int(folder.parents[1].name)
        v = int(folder.parent.name.split('-')[1])
        if not (dest / 'result.json').exists():
            if report_only:
                raise ValueError(f'Missing results in {dest}')
            if detector is None:
                detector = ApexInference()
            headings = spec['train_headings'][v % len(spec['train_headings'])]
            train = [[x, y, h] for (x, y, _), h in zip(spec['train'], headings, strict=True)]
            task, options, record = scenario(dict(spec, train=train), 'train')
            actor = initial_actor(spec, seed)
            if v:
                actor.load_state_dict(
                    torch.load(folder.parents[1] / f'group-{v - 1}' / 'checkpoint.pt', weights_only=True)[
                        'actor'
                    ]
                )
            settings = read(folder / 'simulator_settings.json')
            for attempt in range(4):
                port = 44236 + attempt
                os.environ.update(AIRSIM_HOST='127.0.0.1', AIRSIM_PORT=str(port))
                path = dest / 'settings.json'
                write_json(path, dict(settings, ApiServerPort=port))
                try:
                    with (dest / 'simulator.log').open('a') as log, launch_episode(path, log, record['map']):
                        flight = RescueFlight(
                            task, options, detector, actor, record['object_position'], spec['step_seconds']
                        )
                        result = asyncio.run(repeat(flight, folder, dest, spec))
                    write_json(dest / 'result.tmp', dict(result, retries=attempt))
                    (dest / 'result.tmp').replace(dest / 'result.json')
                    break
                except Exception as exc:
                    print('Retry', folder, attempt, type(exc).__name__, str(exc)[:180], flush=True)
                    if attempt == 3 or isinstance(exc, ValueError):
                        raise
        data = read(dest / 'result.json')
        check_supplement(folder, data, spec)
        t = read(folder / 'metrics.json')['trial']
        s = t['sender']
        legal = action(load_episode(folder), s['uav'], s['tick'])['legal']
        check(sorted([s['original'], *[row['alternative'] for row in data['rows']]]) == sorted(legal), folder)
        rows.extend(dict(seed=seed, episode=folder.name, fresh=data['fresh'], **row) for row in data['rows'])
    dump(root / 'rescue.csv', rows)
    print('Provider substitutions', len(rows), 'verified', sum(r['verified'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--report-only', action='store_true')
    torch.set_num_threads(2)
    args = parser.parse_args()
    run(args.root, args.report_only)
