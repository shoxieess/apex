"""Blind proposals, calibrated separately from the optimization and test pools."""

import numpy as np

from uav_search.grpo_stage6 import read
from uav_search.stage9_teacher import signature
from uav_search.stage12_credit import Responses, Verifier, rule
from uav_search.stage12_jev import FOLLOWUP, QUESTIONS, questions
from uav_search.stage12_task import Mission, seal


def scores(root, env):
    folder = root / env.split
    items = questions(env)
    prompts = FOLLOWUP if env.spec.get('rescue') else QUESTIONS
    expected = signature([prompts, items])
    saved = read(folder / 'questions.json')
    data = read(folder / 'scores.json')
    if signature([saved['questions'], saved['items']]) != expected or data['signature'] != expected:
        raise ValueError('Teacher input mismatch')
    responses = data['scores']
    if not all(r['model'] == 'decision-model' and all(0 <= r[k] <= 1 for k in prompts) for r in responses):
        raise ValueError('Teacher response mismatch')
    return np.array([[r[k] for k in prompts] for r in responses]).reshape(env.n, 2, 2, 2)


def summarize(a):
    # Same-action effect of changed history, and interaction of history with relative action score.
    gap = a[..., 0] - a[..., 1]
    change = gap[:, 0] - gap[:, 1]
    return np.column_stack((a.reshape(len(a), -1), abs(a[:, 0] - a[:, 1]), abs(gap), abs(change), change))


def blocks(env, s):
    value, first = rule(env)
    x = env.x
    features = np.column_stack([x[:, 0, 0], summarize(value), summarize(first)])
    teacher = np.column_stack([summarize(s[..., 0]), summarize(s[..., 1]), summarize(s[..., 0] - s[..., 1])])
    return features, teacher


def predict(train, x, target, alpha):
    scale = train.std(0).clip(0.03)
    a = (train - train.mean(0)) / scale
    z = (x - train.mean(0)) / scale
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (target - target.mean()))
    return target.mean() + z @ w


def rank(root, env):
    calib = Mission(root, 'calib')
    truth = Verifier(Responses(calib), np.arange(calib.n)).values()
    seal(root / 'calib' / 'verification.json', {k: v.tolist() for k, v in truth.items()})
    # Classification plus a continuous term to prioritize larger (absolute) net changes.
    target = truth['conditional'].astype(float) + np.abs(truth['change']) * truth['gate'].any(1)
    s = scores(root, env)
    f, j = blocks(env, s)
    f0, j0 = blocks(calib, scores(root, calib))
    rule_score, first = rule(env)
    d = rule_score[..., 0] - rule_score[..., 1]
    raw = (s[..., 0] - s[..., 1]) / 2
    score_gap = raw[..., 0] - raw[..., 1]
    perm = np.random.default_rng(12001).permutation(env.n)

    def fit(a, b):
        return predict(a, b, target, env.spec['ridge'])

    def fusion(b):
        return fit(np.column_stack((f0, j0)), np.column_stack((f, b)))

    ranks = dict(
        raw=abs(score_gap[:, 0] - score_gap[:, 1]),
        rule=abs(d[:, 0] - d[:, 1]) * first.max((1, 2)),
        features=fit(f0, f),
        jev=fit(j0, j),
        fusion=fusion(j),
        shuffle=fusion(j[perm]),
    )
    ranks['unpaired'] = ranks['fusion']
    seal(root / env.split / 'priorities.json', {k: v.tolist() for k, v in ranks.items()})
    return ranks, score_gap


def select(env, ranks, arm, seed):
    if arm == 'all':
        return np.arange(env.n)
    if arm in ('team', 'score'):
        return np.array([], dtype=int)
    if arm == 'random':
        order = np.random.default_rng(seed + 19000).permutation(env.n)
    else:
        order = np.argsort(-ranks[arm], kind='stable')
    return order[: env.spec['verification_budget']]
