from types import SimpleNamespace

import numpy as np
import torch

from uav_search.grpo_stage12 import (
    Scout,
    assign,
    behavior,
    group_advantage,
    probability,
)
from uav_search.stage12_mining import select
from uav_search.stage12_rescue import correct, critical


def test_group_advantage_and_zero_policy_mean_residual():
    rewards = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    adv = group_advantage(rewards)
    torch.testing.assert_close(adv.mean(-1), torch.zeros(2))
    assert not adv[0].any()
    p = torch.tensor([[[0.2, 0.8], [0.7, 0.3]]])
    actions = torch.tensor([[[0, 1], [0, 1]]])
    gap = torch.tensor([[0.1, -0.1]])
    original = torch.ones_like(actions, dtype=torch.float)
    attr = assign(original, p, actions, gap, torch.ones_like(gap), 5.0)
    torch.testing.assert_close((p * attr[..., 0]).sum(-1), torch.zeros_like(gap))
    assert attr[0, 0, 0, 0] > 0 > attr[0, 1, 0, 0]
    torch.testing.assert_close(attr[..., 1], original)
    untouched = assign(original, p, actions, gap, torch.zeros_like(gap), 5.0)
    torch.testing.assert_close(untouched[..., 0], original)


def test_cannot_change_immutable_action_or_receipt():
    p = torch.tensor([[[0.4, 0.6]]])
    cont = torch.tensor([[[[0.1, 0.4], [0.8, 0.9]]]])
    a = torch.tensor([[[0, 0, 1, 1]]])
    ack = torch.tensor([[[0, 1, 0, 1]]])
    move = torch.tensor([[[0, 1, 1, 0]]])
    out = probability(p, cont, a, ack, move)
    torch.testing.assert_close(out[0, 0], torch.tensor([[0.4, 0.9], [0.4, 0.4], [0.6, 0.8], [0.6, 0.1]]))


def test_symmetric_actor_and_exploration():
    agent = Scout()
    x = torch.randn(8, 2, 2, 16)
    cfg = dict(explore=0.15)
    first, second = behavior(agent, x, cfg)
    other, after = behavior(agent, x.flip(2), cfg)
    torch.testing.assert_close(first.flip(2), other)
    torch.testing.assert_close(second.flip(2), after)
    assert (second > 0.075).all() and (second < 0.925).all()


def test_budget_and_matched_selection():
    env = SimpleNamespace(n=6, spec={'verification_budget': 2})
    ranks = {'fusion': np.array([0.5, 0.3, 0.6, 0.4, 0.1, 0.9])}
    ranks['first_only'] = ranks['fusion']
    for arm in ('fusion', 'first_only'):
        assert select(env, ranks, arm, 99).tolist() == [5, 2]
    assert len(select(env, ranks, 'team', 99)) == 0
    assert len(select(env, ranks, 'random', 99)) == 2


def test_correct_only_reached_follow_up_with_sign_reversal():
    table = np.zeros((1, 2, 2, 2, 2, 4))
    table[0, :, 0, 0, 1, 0] = 0.08
    table[0, :, 0, 1, 1, 0] = -0.045
    probe = SimpleNamespace(table=table, ids=np.array([1]))
    spec = dict(effect_floor=0.02, second_cost=0.045, weight_second=0.9)
    assert critical(table[..., 1, 0], spec).tolist() == [True]
    ids = torch.arange(3)
    cont = torch.full((3, 2, 2, 2), 0.5)
    ack = torch.tensor([[[0, 1], [0, 1]]] * 3)
    adv = torch.zeros(3, 2, 2, 2)
    correct(adv, probe, ids, cont, torch.zeros_like(ack), ack, torch.ones_like(ack), spec)
    assert adv[1, 0, 0, 1] > 0 > adv[1, 0, 1, 1]
    assert not adv[..., 0].any() and not adv[[0, 2]].any()
