"""Cold re-acquisition checks on a selected case. These are not additional layouts."""

import argparse
from pathlib import Path

import torch

from uav_search.apex_branch_map import ApexInference
from uav_search.branch_audit import check, dump
from uav_search.grpo_stage6 import read, write_json
from uav_search.grpo_stage8 import collect, protocol
from uav_search.handoff_table import table
from uav_search.mediation_audit import audit_images, score_policy, summarize_layout
from uav_search.mediation_grpo import digest, load_frozen


def run(root, audit_only):
    spec, rows = protocol(root)
    base = next(row for row in rows if row['id'] == 'test-01')
    # Preserve the index modulo five used for live policy selection.
    layouts = [dict(base, id=f'cold-{i:02}') for i in (1, 6, 11, 16, 21)]
    plan = {
        'source': base['id'],
        'scope': 'Five fresh scene launches on the selected case only, same seed, same policy and intervention order. Retain every result.',
        'frozen': digest(root / 'frozen.json'),
        'layouts': layouts,
    }
    path = root / 'cold_plan.json'
    if path.exists():
        check(read(path) == plan, path)
    else:
        write_json(path, plan)
    actors = {s: load_frozen(root, spec, s) for s in spec['seeds']}
    detector = None
    summary = []
    for row in layouts:
        folder = root / row['id']
        if not (folder / 'flight.json').exists():
            if audit_only:
                raise ValueError(folder)
            if detector is None:
                detector = ApexInference()
            collect(root, spec, row, detector)
        t = table(folder, spec)
        check(t['layout'] == row and t['data']['plan']['seed'] == 2027, folder)
        info = audit_images(folder, spec, t)
        scores = [score_policy(t, actor, s) for s, actor in actors.items()]
        result = summarize_layout(t, scores, info)
        result['eligible'] = result['no_initial_hit'] and result['no_provider_hit']
        result['confirmed'] = result['strict'] and result['eligible']
        summary.append(result)
        print(folder, result['eligible'], result['strict'], result['confirmed'], flush=True)
    dump(root / 'cold.csv', summary)
    counts = {
        k: sum(int(r[k]) for r in summary)
        for k in (
            'flights',
            'blocked',
            'eligible',
            'chain',
            'strict',
            'confirmed',
            'live_flip',
            'live_inward',
            'live_outward',
            'live_hidden',
            'live_rescue',
        )
    }
    write_json(root / 'cold_audit.json', counts)
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.root, args.audit_only)
