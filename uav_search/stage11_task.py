"""Two emergency frequencies. Physical waypoint graph and visual returns, simulated radio acquisition."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np

from uav_search import config
from uav_search.grpo_stage6 import read
from uav_search.grpo_stage10 import source_hashes
from uav_search.stage9_perception import atomic
from uav_search.stage10_policy import World

ASSIGNMENTS = list(product(range(2), repeat=2))
# First two entries address localizer A and B. 2 means no transmission.
SILENT = 2


def protocol(root):
    root.mkdir(exist_ok=True, parents=True)
    spec = read(config.ROOT / 'configs/grpo_stage11.json')
    path = root / 'protocol.json'
    if not path.exists():
        atomic(path, spec)
    if read(path) != spec:
        raise ValueError('Settings changed')
    return spec


@dataclass(frozen=True)
class Layout:
    start: tuple
    relays: tuple
    # The receiver keeps its private contrast. Only absolute strength is broadcast.
    strong: tuple
    noise: tuple
    radio: tuple
    flipped: tuple

    def prior(self, targets, need):
        return tuple(self.noise[j] if j == need else (1 - 2 * targets[j]) * self.strong[j] for j in range(2))

    def packet(self, targets, j):
        return (1 - 2 * targets[j]) * self.radio[j] * (-1 if self.flipped[j] else 1)

    def scout_input(self, ack):
        # Per physical relay, no target identity, receiver ID, sign of evidence, or need label.
        return [
            [
                abs(ack[j]),
                abs(ack[1 - j]),
                self.radio[j],
                self.radio[1 - j],
                float(self.relays[j] == 0),
                float(self.relays[j] == 3),
            ]
            for j in range(2)
        ]


def sample_layout(world, rng, spec, pools, split):
    poses = tuple(int(rng.choice(p)) for p in pools)
    relays = tuple(map(int, rng.choice(np.flatnonzero(world.move[poses[2]] >= 0), 2, replace=False)))
    # Shift the confidence bands at evaluation. Weak returns are independent of the signal source.
    lo, hi, noise = (0.64, 0.98, 0.14) if split == 'train' else (0.46, 0.91, 0.25)
    strong = tuple(rng.uniform(lo, hi, 2).tolist())
    weak = tuple(rng.uniform(-noise, noise, 2).tolist())
    gain = tuple(rng.uniform(0.72, 0.99, 2).tolist())
    flipped = tuple((rng.random(2) < (1 - np.array(gain)) * 0.32).tolist())
    return Layout(poses, relays, strong, weak, gain, flipped)


def paths(world, start, legs):
    # One shortest-in-turns representative per final camera pose. No use of endpoint detections.
    pool = [(start, ())]
    for _ in range(legs):
        pool = [
            (int(d), (*a, k))
            for p, a in pool
            for k, d in enumerate(world.move[p])
            if d >= 0 and (not a or k != 3)
        ]
    best = {}
    for p, a in sorted(pool, key=lambda x: sum(i != 0 for i in x[1])):
        best.setdefault(p, a)
    return [(p, best[p]) for p in sorted(best)]


def score_hit(hit, target, spec):
    if hit is None:
        return False
    return bool(np.linalg.norm(np.subtract(hit['point_ned'], spec['anchors'][target])) < spec['radius_m'])


def chart_features(world, ends, spec):
    # Public approximate search boxes, projected into the camera frame at the end of the path.
    diff = np.array(spec['chart'])[None, :, :] - world.xy[ends, None, :]
    axes = world.aim[ends][:, [0, 2]]
    xy = diff @ axes.transpose(0, 2, 1)
    norm = np.linalg.norm(xy, axis=-1).clip(1)
    u, v = xy[..., 0], xy[..., 1]
    return np.stack([u / 20, v / 20, abs(v) / 20, norm / 20, u / norm, v / norm, abs(v / norm)], -1)


class Search:
    def __init__(self, root, split):
        spec = self.spec = protocol(root)
        base = config.ROOT / spec['source']
        self.split = split
        self.world = w = World(base, read(base / 'protocol.json'), split)
        self.routes = {p: paths(w, p, spec['legs']) for p in range(128) if w.valid[p]}
        # Start set based on flight connectivity alone. Never drop a hard start using a test return.
        pools = [[p for p in range(i, i + 64) if len(self.routes.get(p, ())) >= 2] for i in (0, 64)]
        pools.append([p for p in range(128, 192) if sum(w.move[p] >= 0) >= 2])
        rng = np.random.default_rng(spec[split + '_seed'])
        self.layouts = [sample_layout(w, rng, spec, pools, split) for _ in range(spec[split + '_layouts'])]
        path = root / f'{split}_layouts.json'
        data = dict(sources=source_hashes(base, split), layouts=[asdict(l) for l in self.layouts])
        if not path.exists():
            atomic(path, data)
        import json

        if read(path) != json.loads(json.dumps(data)):
            raise ValueError('Dataset changed')
        self.width = max(map(len, self.routes.values()))
        self.charts = np.zeros((128, self.width, 2, 7), np.float32)
        self.mask = np.zeros((128, self.width), bool)
        self.truth = np.zeros((128, self.width, 2), np.float32)
        for p, options in self.routes.items():
            ends = [d for d, _ in options]
            self.charts[p, : len(ends)] = chart_features(w, ends, spec)
            self.mask[p, : len(ends)] = True
            self.truth[p, : len(ends)] = [
                [score_hit(w.term[d]['hit'], k, spec) for k in range(2)] for d in ends
            ]

    def case(self, index, targets, need):
        layout = self.layouts[index]
        prior = layout.prior(targets, need)
        return dict(
            index=index,
            start=layout.start,
            targets=targets,
            need=need,
            prior=prior,
            scout=layout.scout_input(prior),
            packet=[layout.packet(targets, j) for j in range(2)],
        )
