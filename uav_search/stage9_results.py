"""Paired, layout-level analysis of blind candidate retrieval and history effects."""

import argparse
from pathlib import Path

import numpy as np
import torch

from uav_search.grpo_stage9 import protocol
from uav_search.stage9_audit import audit, dump, require
from uav_search.stage9_perception import atomic

METHODS = ('none_score', 'generic', 'geometry', 'confidence', 'cells', 'none_tv', 'score_gap')


def top_weights(values, k):
    """Expected inclusion weights with random tie-breaking at the cutoff."""
    v = np.asarray(values)
    if not 0 < k <= v.shape[-1]:
        raise ValueError(k)
    threshold = np.partition(v, -k, axis=-1)[..., -k, None]
    high = v > threshold
    same = v == threshold
    return high + same * ((k - high.sum(-1, keepdims=True)) / same.sum(-1, keepdims=True))


def interval(mean, draws):
    return [float(mean), *np.quantile(draws, [0.025, 0.975]).tolist()]


def rank(x):
    return np.sum(x[:, None] > x, 1) + 0.5 * np.sum(x[:, None] == x, 1)


def corr(x, y):
    if not np.std(x) or not np.std(y):
        return None
    return float(np.corrcoef(x, y)[0, 1])


def grouped_draws(rows, count, rng):
    cells = {}
    for i, row in enumerate(rows):
        cells.setdefault(row['quadrant'], []).append(i)
    return np.concatenate([rng.choice(ids, (count, len(ids))) for ids in cells.values()], axis=1)


def report(rows, candidates, details, settings):
    n = len(rows)
    k = settings['top_k']
    rng = np.random.default_rng(settings['seed'] + 1)
    draws = grouped_draws(rows, settings['resamples'], rng)
    indices = (4 * draws[:, :, None] + np.arange(4)).reshape(len(draws), -1)

    def field(name):
        return np.array([a[name] for a in candidates], float)

    def paired(x):
        return interval(x.mean(), x[draws].mean(axis=1))

    def vector(name):
        return np.array([r[name] for r in rows], float)

    def bootstrap_top(scores, labels):
        selected = top_weights(scores[indices], k)
        return (selected * labels[indices]).sum(1) / k

    def pooled(w, labels):
        return float(w @ labels)

    margin = settings['margin']
    truth = field('none_verified')
    drop = field('verified_drop')
    strict = truth * (1 - field('sender_hit')) * (1 - field('own_hit'))
    greedy = strict * (field('none_rescued') >= 3)
    random = truth.mean()
    require(len(truth) == 4 * n, 'Incomplete candidate list')
    scores = field('none_score')
    main = top_weights(scores, k)
    boots = bootstrap_top(scores, truth)
    retrieval = {}
    for key in METHODS:
        x = field(key)
        w = top_weights(x, k)
        hits = pooled(w, truth)
        diff = boots - bootstrap_top(x, truth)
        retrieval[key] = dict(
            hits=hits,
            precision=hits / k,
            recall=hits / truth.sum() if truth.sum() else None,
            verified_drop=pooled(w, drop),
            no_early=pooled(w, strict),
            no_early_greedy=pooled(w, greedy),
            unsolvable=pooled(w, np.repeat(vector('oracle')==0,4)),
            harm=pooled(w, field('none_harm')),
            mean_gain=pooled(w, field('none_g')) / k,
            j_minus_method=interval(pooled(main - w, truth) / k, diff),
            spearman_d=corr(rank(x), rank(field('none_d'))),
            one_per_layout=pooled(top_weights(x.reshape(n, 4), 1).ravel(), truth),
        )
    # Preserve the number of slots each layout got in the real ranking.
    y = truth.reshape(n, 4)
    permutation = rng.random((len(draws), n, 4)).argsort(axis=2)
    perm_hits = (y[np.arange(n)[:, None], permutation] * main.reshape(n, 4)).sum((1, 2))
    selected = top_weights(scores.reshape(n, 4), 1)

    def pick(x):
        return (x.reshape(n, 4) * selected).sum(1)

    def sel(key):
        return pick(field(key))

    selected_rows = []
    log_odds = []
    for i, r in enumerate(rows):
        chosen = i * 4 + int(selected[i].argmax())
        c = candidates[chosen]
        detail = details[r['layout']]
        p = np.array(detail['response_probs']).mean(0)
        y = np.array(detail['outcomes'])
        b = (p @ y)[:, 0, :]
        useful = bool(np.all(b[1] - b[0] >= margin))
        harmful = bool(np.all(b[1] - b[0] <= -margin))
        info = dict(beneficial_prior=useful, harmful_prior=harmful)
        # Exclude all-fail/all-success sweeps from this optional log-odds diagnostic.
        if np.all((y.sum(0) > 0) & (y.sum(0) < 4)):
            v = p @ y
            logits = np.log(np.clip(v, 1e-7, 1 - 1e-7) / np.clip(1 - v, 1e-7, 1))
            a = c['action'] + 1
            log_odds.append(float(((logits[0, a] - logits[0, 0]) - (logits[1, a] - logits[1, 0])).mean()))
        selected_rows.append(dict(**r, **info, **{key: v for key, v in c.items() if key not in r}))
    selected_stats = {}
    for key in (
        'none_value',
        'prior_value',
        'sham_value',
        'none_g',
        'prior_g',
        'sham_g',
        'none_d',
        'prior_d',
        'sham_d',
        'none_score',
        'prior_score',
        'score_gap',
        'g_gap',
        'd_gap',
        'placebo',
    ):
        selected_stats[key] = paired(sel(key))
    selected_stats['net_vs_sham'] = paired(sel('d_gap') - sel('placebo'))
    selected_stats['g_net_vs_sham'] = paired(sel('sham_g') - sel('prior_g'))
    selected_stats['abs_d_gap'] = paired(abs(sel('d_gap')))
    for j in (0, 1):
        selected_stats[f'd_gap{j}'] = paired(sel(f'none_d{j}') - sel(f'prior_d{j}'))
    # Saturation and knowledge checks. The task-return-defined subgroup is descriptive only.
    groups = {}
    for tag, mask in [
        ('prior_boat', vector('prior_boat') > 0),
        ('no_prior_boat', vector('prior_boat') == 0),
        ('no_early', (sel('sender_hit') + sel('own_hit') + sel('history_hit')) == 0),
        ('beneficial_prior', np.array([r['beneficial_prior'] for r in selected_rows])),
        ('harmful_prior', np.array([r['harmful_prior'] for r in selected_rows])),
    ]:
        groups[tag] = dict(
            n=int(mask.sum()),
            **{
                key: float(sel(key)[mask].mean()) if mask.any() else None
                for key in ('none_g', 'prior_g', 'g_gap', 'd_gap', 'score_gap')
            },
        )
    cuts = {}
    for cut in (0.02, 0.05, 0.10):
        ok = np.logical_and.reduce([field('none_' + name) >= cut for name in ('g0', 'g1', 'd0', 'd1')])
        cuts[str(cut)] = {'pool': int(ok.sum()), **{s: pooled(top_weights(field(s), k), ok) for s in METHODS}}
    forced = field('none_verified') * (1 - field('sender_hit'))

    def both(sign):
        return np.logical_and.reduce(
            [sign * (field(f'none_d{t}') - field(f'prior_d{t}')) >= margin for t in (0, 1)]
        )

    stronger = both(-1)
    weaker = both(1)
    pred = field('score_gap')
    shift = field('d_gap')

    def centred(x):
        blocks = x.reshape(n, 4)
        return (blocks - blocks.mean(1, keepdims=True)).ravel()

    # Does revealing the actual history to the judge improve retrieval under that history?
    # Both rankings face identical candidate actions and identical, changed ground truth.
    prior_truth = field('prior_verified')
    prior_rank = top_weights(field('prior_score'), k)
    prior_diff = bootstrap_top(field('prior_score'), prior_truth) - bootstrap_top(scores, prior_truth)
    conditional = dict(
        total=int(prior_truth.sum()),
        kept_scores=pooled(main, prior_truth),
        informed_scores=pooled(prior_rank, prior_truth),
        sham_scores=pooled(top_weights(field('sham_score'), k), prior_truth),
        advantage=interval(pooled(prior_rank - main, prior_truth) / k, prior_diff),
        changed_picks=float(np.abs(prior_rank - main).sum() / 2),
        lost=int((truth * (1 - prior_truth)).sum()),
        gained=int(((1 - truth) * prior_truth).sum()),
    )
    hist = dict(
        conditional_retrieval=conditional,
        verified_decrease=int(drop.sum()),
        robust_decrease=int(weaker.sum()),
        robust_increase=int(stronger.sum()),
        top1_decrease=pooled(selected.ravel(), weaker),
        top1_increase=pooled(selected.ravel(), stronger),
        predicted_direction_correct=int(((weaker & (pred > 0)) | (stronger & (pred < 0))).sum()),
        predicted_decrease_correct=int((weaker & (pred > 0)).sum()),
        predicted_increase_correct=int((stronger & (pred < 0)).sum()),
        score_prior_vs_sham=paired(sel('sham_score') - sel('prior_score')),
        all_score_gap=paired(pred.reshape(n, 4).mean(1)),
        spearman_gap_d=corr(rank(pred), rank(shift)),
        within_layout_gap_d=corr(centred(pred), centred(shift)),
        spearman_gap_g=corr(rank(pred), rank(field('g_gap'))),
        log_odds_n=len(log_odds),
        log_odds_gap=float(np.mean(log_odds)) if log_odds else None,
        selected=selected_stats,
        groups=groups,
    )
    result = dict(
        layouts=n,
        actions=len(candidates),
        top_k=k,
        margin=margin,
        layout_summary=dict(
            oracle=float(vector('oracle').mean()),
            fixed_heading=float(vector('heading').mean()),
            hidden=float(vector('hidden').mean()),
            history=float(vector('history').mean()),
            control=float(vector('control').mean()),
            gain_prior=paired(vector('history') - vector('hidden')),
            gain_sham=paired(vector('control') - vector('hidden')),
            any_first=sum('1' in r['first'] for r in rows),
            any_repeat=sum('1' in r['repeat'] for r in rows),
            consistent=sum(sum(x == y for x, y in zip(r['first'], r['repeat'], strict=True)) for r in rows),
            identical_images=int(vector('identical_images').sum()),
            camera_max=float(vector('camera_max').max()),
            angle_max=float(vector('angle_max').max()),
            prior_changed=int(vector('prior_changed').sum()),
            sham_changed=int(vector('sham_changed').sum()),
        ),
        true_count=int(truth.sum()),
        no_sender_hit=int(forced.sum()),
        no_early=int(strict.sum()),
        no_early_greedy=int(greedy.sum()),
        harm_count=int(sum(field('none_harm'))),
        random_precision=float(random),
        jev_ci=interval(float(main @ truth / k), boots),
        j_minus_random=interval(float(main @ truth / k - random), boots - truth[indices].mean(1)),
        permutation_mean=float(perm_hits.mean()),
        permutation_p=float((1 + (perm_hits >= main @ truth - 1e-8).sum()) / (len(draws) + 1)),
        retrieval=retrieval,
        history=hist,
        sensitivity=cuts,
    )
    rankings = []
    for i in np.argsort(-scores, kind='stable'):
        c = candidates[i]
        rankings.append(dict(rank=len(rankings) + 1, top_weight=main[i], **c))
    return result, rankings, selected_rows


def run(root):
    plan = protocol(root)
    rows, actions, details = audit(root)
    result, rankings, selected = report(rows, actions, details, plan['settings'])
    atomic(root / 'summary.json', result)
    dump(root / 'ranking.csv', rankings)
    dump(root / 'selected.csv', selected)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(run(args.root))
