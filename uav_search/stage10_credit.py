"""Receiver-conditioned discovery, four-step policy integration and paired team continuations."""

from dataclasses import dataclass

import numpy as np

from uav_search.stage9_teacher import score
from uav_search.stage10_policy import TURNS

QUESTION = (
    'Can this intermediate scouting move provide useful new evidence to help the receiver '
    'correctly localize the requested boat over the next four moves? Evaluate the incremental '
    'benefit of this packet given the earlier shared evidence, the receiver observations, legal '
    'directions, and estimated reachability. Discount duplicates, distant distractors, and '
    'conflicting locations. Forecasts are noisy, not outcomes. Do not assume the mission succeeded.'
)


@dataclass
class Proposal:
    episode: int
    tick: int
    s: int
    r: int
    a: int
    alt: int
    importance: float
    priority: float = 0.0

    def states(self, episode, missing):
        state, acts, after = episode[0][self.tick]
        if missing:
            # Intervene only on previous peer receipts, including those from the third vehicle.
            # The provider can see the change via the same demand features used at deployment.
            drops = tuple((t, j, self.r, -1) for t in range(len(state.log)) for j in range(3) if j != self.r)
            state = type(state)(state.poses, state.log, drops)
            after = type(after)(after.poses, after.log, drops)
        return state, acts, after

    def ablate(self, post, packet=-1):
        return post.deliver(self.tick + 1, self.s, self.r, packet)


def candidates(engine, episodes, count, rng, focus=False):
    pool = []
    world = engine.world
    for e, (steps, _) in enumerate(episodes):
        for t, (before, acts, after) in enumerate(steps[:-1]):
            for s, msg in enumerate(after.poses):
                if not world.data[msg] or any(prev[s] == msg for prev in before.log):
                    continue
                p = engine.policy(before)[0][s]
                options = [int(i) for i in np.flatnonzero(p) if i != acts[s]]
                if not options:
                    continue
                alt = max(options, key=lambda i: p[i])
                for r, pose in enumerate(after.poses):
                    if s == r:
                        continue
                    strength = world.signal[pose, msg]
                    if strength.max() == 0:
                        continue
                    probs, can = engine.policy(after)
                    confidence = float(strength[:, 1].max())
                    content = confidence + 0.25 * float(strength[:, 2].max())
                    feasibility = float(probs[r] @ can[r])
                    pool.append(Proposal(e, t, s, r, acts[s], alt, content * (0.2 + feasibility)))
    # Stratified candidate pool: high predicted utility plus random audit slots.
    rng.shuffle(pool)
    if focus:
        seen = set()
        items = []
        for c in pool:
            key = (episodes[c.episode][0][c.tick][0], episodes[c.episode][0][c.tick][1], c.s, c.r)
            if key in seen:
                continue
            seen.add(key)
            shift = sensitivity(engine, c, episodes[c.episode])
            if shift > 1e-5:
                items.append((shift * (0.25 + c.importance), c))
        return [c for _, c in sorted(items, key=lambda x: -x[0])[:count]]
    best = sorted(pool, key=lambda c: -c.importance)
    result = []
    picked = set()
    for c in best[: count // 2] + pool:
        key = (c.episode, c.tick, c.s)
        if key not in picked:
            result.append(c)
            picked.add(key)
        if len(result) >= count:
            break
    return result


def describe(world, receiver, packets):
    points = []
    used = set()
    for v in reversed(packets):
        if v < 0 or v in used:
            continue
        used.add(v)
        for obj in world.data[v]:
            diff = np.asarray(obj['xy']) - world.xy[receiver]
            offset = world.aim[receiver, [0, 2]] @ diff
            points.append(
                dict(
                    label=obj['label'],
                    relative_m=offset.round(1).tolist(),
                    spread_m=round(obj['spread'], 1),
                    cells=obj['count'],
                    relevance=round(obj['score'], 2),
                )
            )
    points.sort(key=lambda p: (p['label'] != 'boat', -p['relevance']))
    return points[:8]


def question(engine, proposal, episode, missing):
    _, _, after = proposal.states(episode, missing)
    r, s = proposal.r, proposal.s
    pose = after.poses[r]
    hist = after.read(r)
    before = proposal.ablate(after)
    prob, can = engine.policy(before)
    p2, c2 = engine.policy(after)
    legal = np.flatnonzero(prob[r])

    def forecast(p, c):
        return {
            TURNS[i]: dict(policy=round(float(p[r, i]), 3), reach4=round(float(c[r, i]), 3)) for i in legal
        }

    def info(views):
        return describe(engine.world, pose, views)

    return dict(
        goal='Locate a weathered wooden boat, with crosswise benches. Multiple similar boats may occur.',
        geometry='[forward, right] meters relative to receiver. Each move turns then travels 4m.',
        receiver_own=info(hist[:, r]),
        earlier_shared=info(np.delete(hist[:-1], r, axis=1).ravel()),
        simultaneous_peer=info([hist[-1, 3 - r - s]]),
        move=dict(turn=TURNS[proposal.a], packet=info([hist[-1, s]])),
        before=forecast(prob, can),
        after=forecast(p2, c2),
    )


def mine(engine, episodes, spec, folder, teacher, rng):
    pool = candidates(engine, episodes, spec['candidates'], rng, spec.get('focus', False))
    questions = []
    for i, c in enumerate(pool):
        for missing in (False, True):
            questions.append(
                (f'{i}-{int(missing)}', QUESTION, question(engine, c, episodes[c.episode], missing))
            )
    if not questions:
        return [], []
    if teacher is None and not (folder / 'scores.json').exists():
        raise ValueError('No cached teacher record')
    score(folder, questions, {QUESTION: teacher})
    from uav_search.grpo_stage6 import read

    scores = read(folder / 'scores.json')['scores']
    for i, c in enumerate(pool):
        v = [scores[f'{i}-{j}'] for j in (0, 1)]
        if any(x['model'] != 'decision-model' or not 0 <= x['score'] <= 1 for x in v):
            raise ValueError('Invalid model score')
        a, b = [x['score'] for x in v]
        c.priority = abs(a - b) + 0.35 * max(a, b) + 0.20 * c.importance
    return pool, sorted(pool, key=lambda c: -c.priority)[: spec['verify']]


def team_pair(engine, state, acts, c, seeds):
    alternative = list(acts)
    alternative[c.s] = c.alt
    result = []
    for seed in seeds:
        pair = []
        for fixed in (acts, alternative):
            _, outcome = engine.play(state, np.random.default_rng(seed), forced=fixed)
            pair.append(outcome)
        result.append(pair)
    delta = np.array([a['reward'] - b['reward'] for a, b in result])
    return result, float(delta.mean())


def verify(engine, c, episode, spec, rng):
    seeds = rng.integers(0, 2**31, size=spec['branches']).tolist()
    record = dict(edge=vars(c), seeds=seeds, conditions=[])
    rows = []
    for missing in (False, True):
        state, acts, after = c.states(episode, missing)
        r = c.r
        world = engine.world
        alternative = int(world.move[state.poses[c.s], c.alt])
        removed = c.ablate(after)
        transplanted = c.ablate(after, alternative)
        restored = c.ablate(removed, after.poses[c.s])
        if not np.array_equal(world.features(restored), world.features(after)):
            raise ValueError('Packet restoration failed')
        samples = []
        depth = min(spec['horizon'], spec['ticks'] - c.tick - 1)
        for condition in [after, removed, transplanted]:
            q, v = engine.response(condition, r, depth)
            p, ability = engine.policy(condition)
            samples.append(dict(q=q.tolist(), value=v, p=p[r].tolist(), forecast=ability[r].tolist()))
        main, empty, alt = [x['value'] for x in samples]
        g, d = main - empty, main - alt
        pair = integrated_pair if spec.get('focus') else team_pair
        outcomes, net = pair(engine, state, acts, c, seeds)
        # Signed sender preferences require agreement between physical action and map-only effects.
        valid = net * d > 0 and abs(d) > 1e-5 and abs(net) > 1e-5
        strength = float(np.sign(net) * np.sqrt(abs(d * net))) if valid else 0.0
        entry = dict(
            missing=missing,
            depth=depth,
            g=g,
            d=d,
            net=net,
            credit=strength,
            samples=samples,
            team=outcomes,
            source=after.poses[c.s],
            alternative=alternative,
            response=episode[0][c.tick + 1][1][r],
        )
        record['conditions'].append(entry)
        rows.append(
            (
                world.features(state)[c.s],
                world.features(after)[r],
                world.features(removed)[r],
                world.features(transplanted)[r],
            )
        )
    full, thin = record['conditions']
    record['interaction'] = thin['d'] - full['d']
    record['net_interaction'] = thin['net'] - full['net']
    return record, rows


def sensitivity(engine, c, episode):
    """Filter by observable changes in demand and in the receiver's policy. No future outcomes."""
    world = engine.world
    probs = []
    providers = []
    for missing in (False, True):
        state, _, post = c.states(episode, missing)
        providers.append(world.features(state)[c.s, :, 19:21])
        alt = c.ablate(post, int(world.move[state.poses[c.s], c.alt]))
        probs.append(engine.policy(post)[0][c.r] - engine.policy(alt)[0][c.r])
    demand = float(np.max(np.abs(providers[0] - providers[1])))
    shift = float(np.abs(probs[1] - probs[0]).sum() * 0.5)
    return np.sqrt(demand * shift).item()


def partition(engine, state, acts):
    """Integrate the next joint decision. Sample further paths only conditional on survival."""
    from itertools import product

    from uav_search.stage10_policy import utility

    world = engine.world
    post, result, _ = world.step(state, acts)
    if result:
        return utility(result, len(state.log)), 0.0, [], []
    p = engine.policy(post)[0].astype(float)
    p /= p.sum(1, keepdims=True)
    reward = 0.0
    states = []
    weights = []
    for joint in product(*(np.flatnonzero(q) for q in p)):
        mass = float(np.prod(p[np.arange(3), joint]))
        nxt, result, _ = world.step(post, joint)
        if result:
            reward += mass * utility(result, len(post.log))
        else:
            states.append(nxt)
            weights.append(mass)
    return reward, sum(weights), states, np.cumsum(weights)


def integrated_pair(engine, state, acts, c, seeds):
    alternative = list(acts)
    alternative[c.s] = c.alt
    parts = [partition(engine, state, fixed) for fixed in (acts, alternative)]
    result = []
    for seed in seeds:
        pair = []
        for immediate, mass, states, cdf in parts:
            tail = None
            reward = immediate
            if mass:
                rng = np.random.default_rng(seed)
                idx = np.searchsorted(cdf, rng.random() * mass, side='right')
                _, tail = engine.play(states[idx], rng)
                reward += mass * tail['reward']
            pair.append(dict(reward=reward, immediate=immediate, survival=mass, tail=tail))
        result.append(pair)
    return result, float(np.mean([a['reward'] - b['reward'] for a, b in result]))
