from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.grpo_stage11 import Team, draw, exact, paired_credit
from uav_search.stage11_task import ASSIGNMENTS, Layout, paths, score_hit


def layout():
    return Layout((0, 64, 128), (2, 1), (0.92, 0.69), (0.14, -0.06), (0.8, 0.95), (False, False))


def test_missing_signal_hidden_and_no_cross_frequency_leakage():
    site = layout()
    for need in (0, 1):
        obs = [site.prior(t, need) for t in ASSIGNMENTS]
        ack = [site.scout_input(o) for o in obs]
        for i, j in enumerate((2, 3, 0, 1) if need == 0 else (1, 0, 3, 2)):
            assert obs[i] == obs[j]
            assert ack[i] == ack[j] == ack[0]
            assert site.packet(ASSIGNMENTS[i], need) == -site.packet(ASSIGNMENTS[j], need)
            assert site.packet(ASSIGNMENTS[i], 1 - need) == site.packet(ASSIGNMENTS[j], 1 - need)


def test_no_forced_failure_without_packet():
    spec = dict(radius_m=5, anchors=[[0, 0, 0], [15, 0, 0]])
    hit = dict(point_ned=[1, 1, 1])
    assert score_hit(hit, 0, spec)
    assert not score_hit(hit, 1, spec)
    assert not score_hit(None, 0, spec)
    assert not score_hit(dict(point_ned=[5, 0, 0]), 0, spec)


def test_graph_uses_only_geometry_and_follows_commands():
    w = SimpleNamespace(move=np.full((5, 4), -1))
    w.move[0, :2] = [1, 2]
    w.move[1, 0] = w.move[2, 2] = 3
    w.move[1, 3] = 4
    assert paths(w, 0, 2) == [(3, (0, 0))]


def test_exhaustive_matches_independent_joint_enumeration():
    torch.manual_seed(1)
    logits = torch.randn(3, 3, 2, 4)
    hit = torch.randint(0, 2, (3, 2, 4)).float()
    gains, net, joint = exact(logits, hit)
    probs = logits.double().softmax(-1)
    for i, b in product(range(3), range(3)):
        expected = sum(
            probs[i, b, 0, a] * hit[i, 0, a] * probs[i, b, 1, c] * hit[i, 1, c]
            for a, c in product(range(4), repeat=2)
        )
        assert joint[i, b].item() == pytest.approx(expected.item())
    assert torch.allclose(net, joint[:, :2] - joint[:, 2:])
    assert gains.shape == (3, 2)


def test_conditioned_credit_needs_both_team_and_receiver():
    g = torch.tensor([[0.4, 0.0]] * 4 + [[0.0, 0.3]] * 4)
    n = g / 2
    j = torch.cat([n, torch.zeros(8, 1)], 1) + 0.4
    preferences, delta, _ = paired_credit(g, n, j)
    assert preferences[0, 0] > 0 > preferences[0, 1] and delta.item() > 0
    g[:4] = 0
    preferences, delta, _ = paired_credit(g, n, j)
    assert preferences[0, 0] == delta.item() == 0


def test_shared_controller_is_local_and_masks_unreachable_routes():
    model = Team()
    sky = torch.randn(1, 2, 4, 2, 7)
    mask = torch.ones(1, 2, 4, dtype=torch.bool)
    mask[:, :, 2] = False
    sig = torch.randn(1, 1, 2, 2)
    before = model.fly(sky, mask, sig)[0]
    sig[..., 0, :] = 0
    after = model.fly(sky, mask, sig)[0]
    assert torch.equal(before[:, :, 1], after[:, :, 1])
    assert torch.all(before.softmax(-1)[..., 2] == 0)


def test_sampled_rewards_follow_camera_routes_only():
    torch.manual_seed(11)
    model = Team()
    ack = torch.randn(4, 2, 6)
    chart = torch.randn(4, 2, 4, 2, 7)
    mask = torch.ones(4, 2, 4, dtype=torch.bool)
    sig = torch.randn(4, 3, 2, 2)
    hit = torch.randint(0, 2, (4, 2, 4)).float()
    bank = SimpleNamespace(
        success=hit, forward=lambda m, i: (m.scan(ack[i]), *m.fly(chart[i], mask[i], sig[i]))
    )
    idx = torch.tensor([2, 3, 1])
    choice, routes, old, adv, reward = draw(bank, model, idx, 12, torch.Generator().manual_seed(13))
    for i, k in enumerate(idx):
        for j in range(12):
            a, b = routes[i, j]
            assert reward[i, j] == hit[k, 0, a] * hit[k, 1, b]
    assert torch.isfinite(old).all() and torch.allclose(adv.mean(1), torch.zeros(3), atol=1e-6)
