"""Intervene on an information path before constructing a sparse action control variate.

The four terms of the two-packet game hold flight and delivery outcomes fixed.
The receipt experiment instead keeps B's evidence at A and resamples C and A.
None of these quantities is passed into the deployed actor.
"""

import numpy as np

from uav_search.stage13_jev import DEMAND, PATHS, eligible
from uav_search.stage13_response import check_response
from uav_search.stage13_task import EMPTY, WAIT


def interaction(values):
    base, early, late, pair = values
    joint = pair - early - late + base
    return dict(
        early=pair - late,
        late=pair - early,
        joint=joint,
        phi_b=early - base + joint / 2,
        phi_c=late - base + joint / 2,
    )


class Intervention:
    def __init__(self, env, batch, old, i, item):
        self.env = env
        self.g = batch.g[i]
        self.h = batch.h[i]
        self.q = batch.q[i]
        self.pc = old.scout[i, 1]
        self.policy = old.berth
        self.b, self.c = item['b'], item['c']
        self.rb, self.rc = item['rb'], item['rc']
        self.threshold = env.spec['verification']
        self.allowed = set(sum(eligible(item), []))
        self.tables = {}
        self.feedback = None

    def game(self, j):
        if j not in self.tables:
            b, c = self.rb, self.rc
            # Restore exactly the same recorded packets, never resample their contents.
            words = self.env.memory[self.g, self.h[j], [EMPTY, b, EMPTY, b], [EMPTY, EMPTY, c, c]]
            values = (self.policy[words] * self.env.hits[self.g]).sum(-1).mean(-1).tolist()
            self.tables[j] = dict(values=values, **interaction(values))
        return self.tables[j]

    def ack(self):
        if self.feedback is not None:
            return self.feedback
        # Row index is C's candidate action, column is the unknown boat.
        words = self.env.memory[self.g, self.h[0], self.rb]
        true = self.pc[self.env.status[self.g, self.h[0], self.rb, EMPTY]]
        hidden = self.pc[self.env.base[self.g, self.h[0]]]
        delivered = (self.policy[words] * self.env.hits[self.g]).sum(-1).T
        u = delivered[:, EMPTY, None] + self.q[1] * (delivered - delivered[:, EMPTY, None]) - self.env.cost
        old_mean = (hidden * u).sum(-1)
        self.feedback = dict(
            tv=float(abs(true - hidden).sum(-1).mean() / 2),
            gain=float(((true - hidden) * u).sum(-1).mean()),
            selected=float((u[:, self.c] - old_mean).mean()),
            utility=u.mean(0).tolist(),
            seen=true.mean(0).tolist(),
            hidden=hidden.mean(0).tolist(),
        )
        return self.feedback

    def decide(self, k):
        # Entries are (history within pair, prefix, action, signed credit).
        # Prefix 0 is B. Prefix 1+r is C after actual B receipt r (r=3: absent).
        if k not in self.allowed:
            return []
        t = self.threshold
        b, c = self.b, self.c
        p = 1 + self.rb
        qb, qc = self.q[0, b], self.q[1, c]
        cost = self.env.cost
        if k == 'ack':
            ack = self.ack()
            if min(ack['gain'], ack['selected']) >= t['ack'] and ack['tv'] >= t['tv']:
                return [(0, 0, b, qb * ack['gain']), (0, p, c, ack['selected'])]
            return []
        v = self.game(0)
        if k == 'early' and v[k] >= t['direct']:
            return [(0, 0, b, qb * v[k] - cost[b])]
        if k == 'late' and v[k] >= t['direct']:
            return [(0, p, c, qc * v[k] - cost[c])]
        if k == 'joint' and v[k] >= t['joint'] and min(v['early'], v['late']) >= t['direct']:
            return [(0, 0, b, qb * v['phi_b'] - cost[b]), (0, p, c, qc * v['phi_c'] - cost[c])]
        if k == 'waste' and c != WAIT and abs(v['late']) <= t['redundancy']:
            before, after = self.env.memory[self.g, self.h[0], self.rb, [EMPTY, self.rc]]
            # A weak receiver ignoring genuinely new information is not redundancy.
            disambiguates = (before[:, None] == before) & (after[:, None] != after)
            if not disambiguates.any():
                return [(0, p, c, qc * v['late'] - cost[c])]
        if k in DEMAND:
            key, slot, action, prob = ('early', 0, b, qb) if k.endswith('_b') else ('late', p, c, qc)
            delta = v[key] - self.game(1)[key]
            if (1 if k.startswith('higher') else -1) * delta >= t['contrast']:
                # Same leg, equal cost. Remove the mean between paired archives.
                return [(0, slot, action, prob * delta / 2), (1, slot, action, -prob * delta / 2)]
        return []


def verify(env, batch, old, items, nominations, exhaustive=False):
    raw = np.zeros((len(batch), 2, 5, 4))
    counts = np.zeros_like(raw)
    logs = []
    for i, (item, chosen) in enumerate(zip(items, nominations, strict=True)):
        test = Intervention(env, batch, old, i, item)
        extra = {k for k in chosen if k.startswith('response_') and 'continuation' in env.spec}
        if (
            len(chosen) > env.spec['nominations_per_pilot']
            or len(extra) > 1
            or not (set(chosen) - extra) <= test.allowed
        ):
            raise ValueError('Invalid nomination')
        accepted = {}
        effects = None
        for k in chosen:
            if k in extra:
                terms, effects = check_response(test, k, env.spec)
            else:
                terms = test.decide(k)
            if terms:
                accepted[k] = terms
                for j, p, a, amount in terms:
                    raw[i, j, p, a] += amount
                    counts[i, j, p, a] += 1
        row = dict(slot=i, chosen=chosen, verified=accepted)
        if effects is not None:
            row['response_effects'] = effects
        if exhaustive:
            # Audit only. Never extend the actor's support with unelected paths.
            row.update(eligible=sorted(test.allowed), valid=[k for k in [*PATHS, *DEMAND] if test.decide(k)])
        row.update(games={str(j): v for j, v in test.tables.items()}, ack=test.feedback)
        logs.append(row)
    return raw / np.maximum(1.0, counts), logs
