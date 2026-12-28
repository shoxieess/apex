"""Small exact reference environment, independent of any trained models or survey files."""

from functools import lru_cache
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.stage12_credit import Responses, Verifier


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def make_env(cost=0.045):
    # Pose zero has a high-scoring padded route. Pose one has a real route that misses both sites.
    charts = np.array([[[1.2, -1], [-0.8, 1.3], [6, 6]], [[-1.5, 1], [0.3, 0.1], [1.7, -0.8]]])
    search = SimpleNamespace(
        charts=charts[..., None].astype(np.float32),
        mask=np.array([[True, True, False], [True, True, True]]),
        truth=np.array([[[1, 0], [0, 1], [0, 0]], [[0, 1], [0, 0], [1, 0]]], dtype=np.float32),
        width=3,
    )

    def decode(signal):
        z = 0.83 * signal[..., 0] + 1.6 * signal[..., 1]
        return torch.stack((z, -z), -1)

    return SimpleNamespace(
        team=SimpleNamespace(visibility=torch.nn.Identity(), decoder=decode),
        search=search,
        spec=dict(effect_floor=0.02, interaction_floor=0.06, second_cost=cost),
        cost=cost,
        cameras=np.array([[0, 1], [1, 0]]),
        prior=np.array([[[0.18, 0.71], [0.71, 0.18]], [[0.37, 0.65], [0.65, 0.37]]]),
        q=np.array([[[0.86, 0.31], [0.52, 0.93]], [[0.69, 0.81], [0.95, 0.45]]]),
        link=np.array([[[0.6, 1.0], [0.8, 1.0]], [[0.55, 0.74], [0.92, 0.63]]]),
        follow=np.array([[0, 1], [1, 0]]),
    )


def observations(target, strength):
    """Enumerate signed sensor returns for a given beacon, including both error directions."""
    magnitude = (1 - 2 * target) * strength
    return [(magnitude, (1 + strength) / 2), (-magnitude, (1 - strength) / 2)]


def route_distribution(search, greedy):
    @lru_cache(None)
    def routes(pose, prior, packet):
        valid = np.flatnonzero(search.mask[pose])
        view = 1 / (1 + np.exp(-search.charts[pose, valid, :, 0].astype(float)))
        weight = 1 / (1 + np.exp(-2 * (0.83 * prior + 1.6 * packet)))
        logits = 10 * (weight * view[:, 0] + (1 - weight) * view[:, 1])
        if greedy:
            return [(valid[logits.argmax()], 1.0)]
        mass = np.exp(logits)
        return list(zip(valid, mass / mass.sum(), strict=True))

    return routes


@pytest.mark.parametrize('greedy', [False, True])
def test_marginal_response_per_camera_and_packet(greedy):
    env = make_env()
    responses = Responses(env)
    routes = route_distribution(env.search, greedy)
    actual = responses.enumerate([1, 0], greedy)
    expected = np.zeros((2, 2, 2, 5))
    for row, i in enumerate([1, 0]):
        for h, receiver in product(range(2), repeat=2):
            pose = env.cameras[i, receiver]
            for k, q in enumerate([0, *env.q[i].ravel()]):
                for target in (0, 1):
                    for (prior, p), (packet, r) in product(
                        observations(target, env.prior[i, h, receiver]), observations(target, q)
                    ):
                        for route, prob in routes(pose, prior, packet):
                            hit = env.search.truth[pose, route, target]
                            expected[row, h, receiver, k] += 0.5 * p * r * prob * hit
    np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_sampled_outcomes_only_visit_valid_routes_and_read_the_selected_hit():
    responses = Responses(make_env())
    pose = torch.tensor([0, 0, 1, 1, 1])
    prior = packet = torch.zeros(5)
    target = torch.tensor([0, 0, 1, 0, 0])
    p = responses.probs(pose, prior, packet)
    assert p[0, 2] == 0
    # Pick the middle of each legal route's probability interval.
    chosen = torch.tensor([0, 1, 0, 1, 2])
    quantile = (p.double().cumsum(-1) - 0.5 * p)[torch.arange(5), chosen]
    hits, actual = responses.outcomes(pose, prior, packet, target, quantile)
    assert torch.equal(actual, chosen)
    assert hits.tolist() == [1, 0, 1, 0, 1]


def brute_branch(env, routes, i, h, first, ack, fly):
    """Jointly enumerate the two targets, four noisy signs, second receipt and both final routes."""
    second = env.follow[i, first]
    result = np.zeros(4)
    for targets in product(range(2), repeat=2):
        signals = [
            observations(targets[j], strength)
            for j, strength in [
                (0, env.prior[i, h, 0]),
                (1, env.prior[i, h, 1]),
                (first, env.q[i, first, 0]),
                (second, env.q[i, first, 1]),
            ]
        ]
        delivery = fly * env.link[i, first, 1]
        for event in product(*signals, [(False, 1 - delivery), (True, delivery)]):
            (p0, p1, packet, followup, delivered), weights = zip(*event, strict=True)
            mass = np.prod(weights) / 4
            if not mass:
                continue
            for removed in (False, True):
                channels = [[], []]
                if ack and not removed:
                    channels[first].append(packet)
                if delivered:
                    channels[second].append(followup)
                a, b = env.cameras[i]
                options = [
                    routes(pose, prior, max(messages, key=abs, default=0.0))
                    for pose, prior, messages in zip((a, b), (p0, p1), channels, strict=True)
                ]
                for (ra, pa), (rb, pb) in product(*options):
                    hit = (env.search.truth[a, ra, targets[0]], env.search.truth[b, rb, targets[1]])
                    result[2 * removed] += mass * pa * pb * (float(all(hit)) - fly * env.cost)
                    result[2 * removed + 1] += mass * pa * pb * hit[first]
    return result


@pytest.mark.parametrize('greedy', [False, True])
def test_verifier_joint_brute_force_and_receipt_conditioned_policy(greedy):
    env = make_env()
    routes = route_distribution(env.search, greedy)
    verifier = Verifier(Responses(env), [1, 0], greedy)
    ref = np.zeros((2, 2, 2, 2, 2, 4))
    for row, i in enumerate([1, 0]):
        for h, a, ack, fly in product(range(2), repeat=4):
            ref[row, h, a, ack, fly] = brute_branch(env, routes, i, h, a, ack, fly)
    np.testing.assert_allclose(verifier.table, ref, atol=3e-7)

    cont = np.linspace(0.08, 0.94, 16).reshape(2, 2, 2, 2)
    choice = np.array([[[0.7, 0.3], [0.2, 0.8]], [[0.4, 0.6], [0.9, 0.1]]])
    expected = np.zeros((2, 2, 2, 4))
    extra = np.zeros((2, 2))
    oracle = np.zeros((2, 2))
    for row, i in enumerate([1, 0]):
        for h in range(2):
            policies = []
            for a in (0, 1):
                p = env.link[i, a, 0]
                for miss, received in product(range(2), repeat=2):
                    policies.append((1 - p) * ref[row, h, a, 0, miss, 0] + p * ref[row, h, a, 1, received, 0])
                for ack, weight in enumerate((1 - p, p)):
                    fly = cont[row, h, a, ack]
                    stop, go = ref[row, h, a, ack]
                    expected[row, h, a] += weight * (stop + fly * (go - stop))
                    extra[row, h] += choice[row, h, a] * weight * fly
            oracle[row, h] = max(policies)
    team, focal, no_team, no_focal = np.moveaxis(expected, -1, 0)
    values = verifier.values(cont)
    np.testing.assert_allclose(values['team'], team, atol=3e-7)
    np.testing.assert_allclose(values['gain'], focal - no_focal, atol=3e-7)
    np.testing.assert_allclose(values['net'], team - no_team, atol=3e-7)
    gap = team[:, :, 0] - team[:, :, 1]
    np.testing.assert_allclose(values['change'], gap[:, 0] - gap[:, 1], atol=4e-7)
    value, success, flights = verifier.utility(choice, cont)
    np.testing.assert_allclose(value, (team * choice).sum(-1), atol=3e-7)
    np.testing.assert_allclose(flights, extra)
    np.testing.assert_allclose(success, value + extra * env.cost)
    np.testing.assert_allclose(verifier.best_utility(), oracle, atol=3e-7)


def test_withdrawal_preserves_delivery_status_and_reveals_weaker_repeat():
    env = make_env()
    verifier = Verifier(Responses(env), [0])
    table = verifier.table[0]
    # With no first receipt, withdrawing it must have zero effect for either follow-up choice.
    np.testing.assert_allclose(table[:, :, 0, :, :2], table[:, :, 0, :, 2:])
    # B gets a stronger repeat with certainty, so withdrawing the first packet changes nothing.
    np.testing.assert_allclose(table[:, 1, 1, 1, :2], table[:, 1, 1, 1, 2:])
    # A keeps its strong first packet until withdrawal, which exposes the weaker second one.
    np.testing.assert_allclose(table[:, 0, 1, 1, 1], table[:, 0, 1, 0, 1])
    np.testing.assert_allclose(table[:, 0, 1, 1, 3], table[:, 0, 0, 1, 1])
    assert np.max(np.abs(table[:, 0, 1, 1, 3] - table[:, 0, 1, 0, 3])) > 1e-3
    # Switching the follow-up to the teammate cannot change the first recipient's own marginal.
    cross = Verifier(Responses(env), [1]).table[0]
    np.testing.assert_allclose(cross[:, :, 1, 1, 1::2], cross[:, :, 1, 0, 1::2])


def test_second_leg_cost_has_no_direct_packet_credit():
    billed = Verifier(Responses(make_env(cost=0.15)), [0, 1])
    free = Verifier(Responses(make_env(cost=0.0)), [0, 1])
    np.testing.assert_allclose(free.table[..., 1, ::2] - billed.table[..., 1, ::2], 0.15)
    np.testing.assert_allclose(free.table[..., 0, :], billed.table[..., 0, :])
    for key in ('gain', 'net'):
        np.testing.assert_allclose(free.values()[key], billed.values()[key], atol=1e-12)


def test_nomination_requires_direct_packet_credit_in_at_least_one_history():
    env = make_env()
    env.spec.update(effect_floor=0.08, interaction_floor=0.09)
    verified = Verifier(Responses(env), [0, 1]).values()
    # Layout zero clears the net threshold only in history one. Both layouts have a large interaction.
    assert np.all(np.abs(verified['change']) > 0.09)
    assert verified['gate'].tolist() == [[False, True], [False, False]]
    assert verified['conditional'].tolist() == [True, False]
    env.spec['interaction_floor'] = 0.5
    assert not Verifier(Responses(env), [0, 1]).values()['conditional'].any()

    # A valuable follow-up alone must not turn an undeliverable first packet into positive credit.
    env.spec.update(effect_floor=0.001, interaction_floor=0.001)
    env.link[:, :, 0] = 0
    undelivered = Verifier(Responses(env), [0, 1]).values()
    np.testing.assert_array_equal(undelivered['net'], 0)
    assert np.abs(undelivered['change']).max() > 0.001
    assert not undelivered['conditional'].any()
