from types import SimpleNamespace

import numpy as np
import pytest
import torch

from uav_search.grpo_stage13 import group_credit, surrogate, tensors
from uav_search.stage13_credit import Intervention, verify
from uav_search.stage13_jev import PROMPTS, eligible, nominate
from uav_search.stage13_scene import CODES, read_mast
from uav_search.stage13_task import (
    STATUS,
    WORDS,
    Batch,
    Frozen,
    Team,
    action_path,
    put,
    receive,
)


def fixture():
    bits = np.array([CODES])
    m = receive(bits, bits, bits)
    threshold = dict(direct=0.04, joint=0.035, contrast=0.08, ack=0.0125, tv=0.08, redundancy=0.01)
    env = SimpleNamespace(
        memory=m,
        hits=np.eye(4)[None],
        cost=np.array([0.055] * 3 + [0]),
        status=STATUS[m],
        base=STATUS[m[:, :, 3, 3]],
        readable=np.ones((2, 1, 4, 4), bool),
        spec=dict(
            leg_cost=0.055,
            verification=threshold,
            nominations_per_pilot=2,
            temperature=0.4,
            control_weight=0.65,
        ),
    )
    q = np.ones((1, 2, 4))
    q[:, :, 3] = 0
    batch = Batch(np.array([0]), np.array([[0, 1]]), q)
    a = np.array([((word == 0) | (bits[0] + 1 == word)).all(-1) for word in WORDS], float)
    a[a.sum(1) == 0] = 1
    a /= a.sum(1, keepdims=True)
    s = np.zeros((1, 2, 8, 4))
    s[..., 0] = 1
    s[0, 1, 1] = [0, 1, 0, 0]
    return env, batch, Frozen(s, a), dict(b=0, c=1, rb=0, rc=1, state={})


def test_four_world_game_conservation_and_demand_direction():
    args = fixture()
    test = Intervention(*args[:3], 0, args[-1])
    v = test.game(0)
    assert v['values'] == [0.25, 0.5, 0.5, 1]
    assert v['joint'] == 0.25
    assert v['phi_b'] + v['phi_c'] == v['values'][3] - v['values'][0]
    assert len(test.decide('joint')) == 2
    assert test.game(1)['early'] == 0
    assert test.decide('higher_b') == [(0, 0, 0, 0.25), (1, 0, 0, -0.25)]
    assert test.decide('lower_b') == []
    assert test.decide('higher_c') == []


def test_receipt_path_resamples_c_and_keeps_payload_at_a():
    e, b, f, item = fixture()
    test = Intervention(e, b, f, 0, item)
    assert test.ack()['gain'] == pytest.approx(0.5)
    assert test.ack()['tv'] == 1
    assert len(test.decide('ack')) == 2
    f.scout[0, 1, 1] = f.scout[0, 1, 0]
    assert not Intervention(e, b, f, 0, item).decide('ack')


def test_erasure_duplicate_and_blind_recipient():
    e, b, f, item = fixture()
    item.update(c=0, rc=0)
    test = Intervention(e, b, f, 0, item)
    assert test.game(0)['joint'] == -0.25
    assert not test.decide('joint')
    assert test.decide('waste')[0][-1] == -0.055
    item['rc'] = 3
    assert 'waste' not in eligible(item)[0]
    item.update(c=1, rc=1)
    f.berth[:] = 0.25
    assert not Intervention(e, b, f, 0, item).decide('waste')
    assert put(put(0, 0, 0), 0, 1) == 1
    assert put(0, 1, None) == 0


def test_nomination_alone_can_open_and_close_credit_and_change_sign():
    e, b, f, item = fixture()
    scores = dict.fromkeys(PROMPTS, 0.01)
    scores.update(model='decision-model', joint=0.98, higher_b=0.96)
    names = nominate(scores, item)
    c, report = verify(e, b, f, [item], [names])
    assert c[0, 1, 0, 0] < 0 < c[0, 0, 0, 0]
    assert 'joint' in report[0]['verified']
    assert c[0, 0, 1, 1] > 0 and not c[0, 0, 2:].any()
    assert np.array_equal(verify(e, b, f, [item], [names], True)[0], c)
    scores.update(waste=0.99, lower_b=0.99)
    assert not verify(e, b, f, [item], [nominate(scores, item)])[0].any()
    item['rb'] = item['rc'] = 3
    assert not nominate(scores, item)
    scores['waste'] = float('nan')
    with pytest.raises(ValueError):
        nominate(scores, item)


def test_control_gradient_recovers_expected_policy_gradient_even_with_bad_teacher():
    logits = torch.tensor([0.3, -0.9, 0.5, 0.8], dtype=torch.double, requires_grad=True)
    p = logits.softmax(-1)
    old = p.detach()
    values = torch.tensor([-0.3, 0.7, 0.9, 0.0], dtype=torch.double)
    control = torch.tensor([32.0, -6.0, 1.0, 13.0], dtype=torch.double)
    actions = torch.arange(4)
    adv = values - 0.19
    obj = surrogate(p.expand(4, -1), old.expand(4, -1), actions, adv, control.expand(4, -1), 0.2)
    corrected = torch.autograd.grad(obj @ old, logits, retain_graph=True)[0]
    target = torch.autograd.grad(p @ values, logits)[0]
    torch.testing.assert_close(corrected, target, atol=1e-12, rtol=0)


def test_prefix_conditioning_and_target_exclusion():
    e, b, f, item = fixture()
    c, _ = verify(e, b, f, [item], [['joint', 'higher_b']])
    y = np.broadcast_to(np.arange(4), (1, 2, 4))
    path = action_path(e, b, f, y, np.random.default_rng(0))
    assert path['success'].all()
    assert (path['b'] == 0).all() and (path['c'] == 1).all()
    control = tensors(path, f, c, e.spec)[-1]
    assert not control[..., 2, :].any() and control[0, 0, 0, 1].any()
    path['rb'][0, 0, 0] = 3
    assert not tensors(path, f, c, e.spec)[-1][0, 0, 0, 1].any()
    assert not group_credit(np.ones((3, 4))).any()
    np.testing.assert_allclose(group_credit(np.array([[1.0, 0.0, 0.0]])), [[1.0, -0.5, -0.5]])


def test_leg_relabeling_equivariance_and_no_hidden_policy_input():
    actor = Team()
    q = torch.rand((3, 2, 4))
    shuffle = [2, 0, 1, 3]
    z, a = actor(q)
    zp, ap = actor(q[:, :, shuffle])
    torch.testing.assert_close(a, ap)
    for h in range(8):
        k = sum(((h >> axis) & 1) << j for j, axis in enumerate(shuffle[:3]))
        torch.testing.assert_close(z[:, :, h, shuffle], zp[:, :, k])
    torch.testing.assert_close(z[:, 1], actor(q * torch.tensor([[[0.0], [1.0]]]))[0][:, 1])


def test_sensor_uses_depth_and_abstains_on_ambiguous_or_missing(monkeypatch):
    view = SimpleNamespace(depth=None, fov=90, position=None, orientation=None)
    frame = SimpleNamespace(target=view)
    cfg = dict(min_points=40, min_ratio=4.0)

    def read(points):
        monkeypatch.setattr(
            'uav_search.stage13_scene.depth_image_to_world_points', lambda *_: np.array(points)
        )
        return read_mast(frame, [[0, 0], [5, 5]], cfg)['bit']

    a = [[0.0, 0.1, -1.0]] * 60
    b = [[5.0, 5.0, -1.0]] * 60
    assert read(a) == 0 and read(b) == 1
    assert read(a + b) is None and read(a[:4]) is None


def test_exact_greedy_evaluation_integrates_link_and_cost():
    from uav_search.stage13_report import evaluate

    e, b, f, item = fixture()
    b.q[0, 0, 0] = 0.5
    results = evaluate(e, b, f)
    # When B arrives, C reads column and solves the task. If it fails, C reads row.
    assert results['success'][0, 0].mean() == pytest.approx(0.75)
    assert results['ack_success'][0, 0].mean() == pytest.approx(0.25)
    assert results['legs'][0, 0].mean() == 2
    assert results['utility'][0, 0].mean() == pytest.approx(0.64)
    assert results['interaction'][0, 0].mean() == pytest.approx(0.125)


def test_online_uses_same_decentralized_action_distributions_as_enumeration():
    from uav_search.stage13_live import choose

    actor = Team()
    rng = np.random.default_rng(445)
    q = rng.random((2, 3))
    f = actor.freeze(Batch(np.array([0]), np.array([[0, 1]]), np.pad(q, ((0, 0), (0, 1)))[None]))
    for word, h in enumerate(STATUS):
        for j in range(3):
            action, prob = choose(actor, q.tolist(), j, word)
            expected = f.berth[word] if j == 2 else f.scout[0, j, h]
            np.testing.assert_allclose(prob, expected, atol=1e-6)
            assert action == int(expected.argmax())


def test_conditional_branches_include_loss_and_do_not_forgive_sunk_cost():
    from uav_search.stage13_conditional import partitions, suffix

    e, b, f, item = fixture()
    b.q[0, 0, 0] = 0.4
    b.q[0, 1, 1] = 0.7
    _, log = verify(e, b, f, [item], [['joint']])
    masks = partitions(log)
    d = suffix(e, b, f, np.zeros((1, 2, 3), int), masks)
    np.testing.assert_allclose(d.sum((-1, -2)), masks)
    # B row received -> C reads column. B dropped -> C supplies row.
    assert d[0, 0, 0, 0, 1, 2] == pytest.approx(0.4 * (0.7 + 0.3 * 0.5) + 0.6 * 0.5)
    assert d[0, 0, 0, 3, 1, 1] == pytest.approx(0.5)
    assert d[0, 0, 1, 1, 1, 1] == pytest.approx(0.7 + 0.3 * 0.5)
    assert d[0, 0, 1, 3, 1, 0] == pytest.approx(0.5)
    assert not d[0, 1].any()


def test_opposite_return_signs_match_exact_clipping_for_changed_policy_and_gradient():
    from uav_search.grpo_stage13 import clipped
    from uav_search.stage13_conditional import signed_surrogate

    logits = torch.tensor([0.8, -1.2], dtype=torch.double, requires_grad=True)
    old = torch.tensor([0.4, 0.6], dtype=torch.double)
    pi = logits.softmax(-1)
    dist = torch.tensor([[0.2, 0.3, 0.5], [0.5, 0.25, 0.25]], dtype=torch.double)
    advantages = torch.tensor([-1.3, -0.3, 0.7], dtype=torch.double)
    signs = dist * advantages * old[:, None]
    pos, neg = signs.clamp(min=0).sum(-1), signs.clamp(max=0).sum(-1)
    observed = signed_surrogate(pi / old, pos, neg, 0.2)
    exact = (clipped((pi / old)[:, None], advantages, 0.2) * dist * old[:, None]).sum()
    torch.testing.assert_close(observed, exact)
    expected_grad = torch.autograd.grad(exact, logits, retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(observed, logits)[0], expected_grad)
    assert abs(float(observed.detach()) - float(clipped((pi / old).detach(), pos + neg, 0.2).sum())) > 0.005


def test_signed_coefficients_on_actual_prefix_and_loo_baseline():
    from uav_search.stage13_conditional import coefficients, partitions, suffix

    e, b, f, item = fixture()
    f.scout[0, 0, 0] = [0.6, 0.0, 0.0, 0.4]
    f.scout[0, 1, 1] = [0.0, 0.75, 0.0, 0.25]
    _, log = verify(e, b, f, [item], [['joint']])
    masks = partitions(log)
    y = np.zeros((1, 2, 16), int)
    d = suffix(e, b, f, y, masks)
    path = action_path(e, b, f, y, np.random.default_rng(13))
    p, pos, neg, stats = coefficients(path, f, masks, d, e.spec)
    assert stats['active'] > 0
    assert stats['moment_after'] < stats['moment_before']
    a = np.where(path['rb'][0, 0] == 0)[0][0]
    peer = np.delete(path['utility'][0, 0], a).mean()
    takes_c = pos[0, 0, a, 1] + neg[0, 0, a, 1]
    assert takes_c[1] == pytest.approx(0.75 * (1 - 0.11 - peer) / 0.4)
    assert takes_c[3] == pytest.approx(0.25 * (0.5 - 0.055 - peer) / 0.4)
    plain = (path['utility'][0, 0, a] - peer) / 0.4
    assert (pos[0, 0, a, 2] + neg[0, 0, a, 2]).sum() == pytest.approx(plain)


def test_anticipating_policy_matches_onboard_forecast_without_seeing_future_reads():
    from uav_search.stage13_live import choose
    from uav_search.stage13_response import ResponseTeam

    actor = ResponseTeam()
    q = np.array([[0.46, 0.32, 0.17], [0.27, 0.991, 0.35]])
    b = Batch(np.array([0]), np.array([[2, 4]]), np.pad(q, ((0, 0), (0, 1)))[None])
    frozen = actor.freeze(b)
    for word, h in enumerate(STATUS):
        for j in range(3):
            a, p = choose(actor, q.tolist(), j, word)
            expected = frozen.berth[word] if j == 2 else frozen.scout[0, j, h]
            np.testing.assert_allclose(p, expected, atol=1e-6)
            assert a == expected.argmax()
    z, _ = actor(torch.tensor(q[None], dtype=torch.float32))
    rev, _ = actor(torch.tensor(q[None, :, ::-1].copy(), dtype=torch.float32))
    for i in range(8):
        r = int(f'{i:03b}'[::-1], 2)
        torch.testing.assert_close(z[:, :, i, [2, 1, 0, 3]], rev[:, :, r])


def test_judge_forecasts_physical_effect_without_revealing_targets():
    from uav_search.stage13_belief import predictions
    from uav_search.stage13_response import check_response, projection
    from uav_search.stage13_task import put

    e, b, f, item = fixture()
    codes = np.array(CODES)
    # Controlled compatible-class judgments in this unit test only.
    raw = np.array([((w == 0) | (w == codes + 1)).all(-1) for w in WORDS], float)
    mass, utility = predictions(raw, f)
    b.q[:, :, :3] = [[0.47, 0.19, 0.12], [0.26, 0.989, 0.37]]
    b.h[:] = [2, 4]
    for h in range(8):
        pick = (
            3
            if h.bit_count() >= 2
            else max([j for j in range(3) if not h & (1 << j)], key=lambda j: b.q[0, 1, j])
        )
        f.scout[0, 1, h] = np.eye(4)[pick]
    spec = dict(response_floor=0.035)
    pred = projection([put(0, 1, 1), put(0, 2, 0)], mass, utility, f.scout[0, 1], b.q[0], 0.055)
    assert pred[0, 0] > 0.02 and pred[1, 0] < -0.02
    probe = Intervention(e, b, f, 0, item)
    terms, observed = check_response(probe, 'response_0_up', spec)
    np.testing.assert_allclose(pred[:, 0], observed, atol=1e-12)
    assert len(terms) == 2 and not check_response(probe, 'response_0_down', spec)[0]
    weak_mass, weak_values = predictions(np.ones_like(raw), f)
    uninformative = projection(
        [put(0, 1, 1), put(0, 2, 0)], weak_mass, weak_values, f.scout[0, 1], b.q[0], 0.055
    )
    assert abs(uninformative[0, 0] - uninformative[1, 0]) < 1e-10


def test_native_jev_contract_and_mixed_provider_rejection():
    import json

    from uav_search.stage13_belief import native_query, valid_model

    class Client:
        def post(self, endpoint, **kwargs):
            data = kwargs['json']
            assert set(data) == {'model', 'state', 'questions'}
            assert json.loads(data['state']) == {'known': 0}
            assert data['questions'] == {'v0': {'type': 'noul', 'instructions': 'matches?'}}
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {'model': 'jev-1.16', 'answers': {'v0': {'type': 'noul', 'noul': 0.95}}},
            )

    teacher = SimpleNamespace(model='jev-latest', client=Client(), endpoint='unused')
    assert native_query(teacher, {'known': 0}, {'v0': 'matches?'}) == dict(model='jev-1.16', v0=0.95)
    assert not valid_model('decision-model', 'jev-1.16')
    assert not valid_model('jev-latest', 'decision-model')
    teacher.model = 'jev-1.14'
    with pytest.raises(ValueError):
        native_query(teacher, {'known': 0}, {'v0': 'matches?'})


def test_all_actions_counted_when_another_flight_dominates():
    from uav_search.stage13_decision import analyze_choice, classify

    options = {2: np.array([0.69, 0.36, 0.81, 0.51]), 4: np.array([0.33, 0.28, 0.29, 0.39])}
    row = dict(
        leg=0,
        condition=5,
        choice_high=2,
        choice_low=3,
        high_archive=2,
        low_archive=4,
        high=0.18,
        low=-0.06,
        sign_change=True,
        best=False,
        took_and_avoided=False,
        held_in_low=True,
        material=True,
    )
    result = analyze_choice(row, options)
    stats = classify([result, result])
    assert stats['alternative']['better_taken'] == stats['reversal']['both_optimal'] == 2
    assert stats['reversal']['unique_scenarios'] == 1
    assert stats['reversal']['strict_switch'] == 0
    with pytest.raises(ValueError):
        analyze_choice(dict(row, leg=1), options)


def test_vectorized_confirmation_replays_one_context_at_a_time():
    from uav_search.stage13_confirmation import pairing, summarize
    from uav_search.stage13_decision import analyze_choice
    from uav_search.stage13_demand import values
    from uav_search.stage13_forecast import evaluate, evidence
    from uav_search.stage13_task import links

    env, _, _, _ = fixture()
    env.spec['response_margin'] = 0.02
    env.keys = ['test']
    rng = np.random.default_rng(5757)
    raw = rng.random((27, 4))
    batch = Batch(np.zeros(19, dtype=int), np.tile([1, 2, 4], (19, 1)), links(rng, 19, True))
    old = Team().freeze(batch)
    q = values(env, batch, old)
    f = evidence(old, batch.q, raw, 0.055)
    arrays = pairing(q[None, None], f[None, None], old.scout[:, 0, [1, 2, 4]][None, None], 0.02, 0.08)
    for item in evaluate(env, batch, None, old, raw, 11):
        i, j = item['condition'], item['leg']
        row = analyze_choice(item, dict(zip([1, 2, 4], q[i], strict=True)))
        for key, v in arrays.items():
            field = dict(
                reverse='sign_change',
                direction='correct_direction',
                p_delta='p_change',
                strict='took_and_avoided',
                predicted_reverse='forecast_reversal',
                held='held',
                avoid='avoided_when_costly',
            ).get(key, key)
            row['held'] = row['took_and_avoided'] and row['held_in_low']
            assert float(v[0, 0, i, j]) == pytest.approx(float(row[field]))
    assert summarize(arrays)['all']['distinct_layout_link_leg'] == 57


def test_model_compatibility_audit_excludes_four_inconsistent_words():
    from uav_search.stage13_decision import compatibility

    raw = np.ones((27, 4))
    report = compatibility(raw)
    assert report['n'] == 108 and report['consistent_n'] == 92
    assert report['all_four_correct'] == 1 and report['all_correct'] == 32
