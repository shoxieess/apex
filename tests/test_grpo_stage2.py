import json
from pathlib import Path

import pytest

from uav_search.fleet_search import load_profile
from uav_search.grpo_stage2 import layouts
from uav_search.grpo_report import paired


def test_held_out_layouts_are_distinct_and_separated():
    spec = json.loads(Path('configs/grpo_stage2.json').read_text())
    train, _ = load_profile(Path(spec['profile']), 2)
    held_out = layouts(train, spec['held_out'])
    assert len(held_out) == 3
    for layout in held_out.values():
        assert layout.target_id == train.target_id
        for a, b in zip(train.aircraft, layout.aircraft):
            assert a.spawn_ned != b.spawn_ned and a.region_xy != b.region_xy
        assert layout.aircraft[0].separation(layout.aircraft[1]) >= layout.min_separation_m
    with pytest.raises(ValueError):
        layouts(train, dict(a=spec['held_out']['near'], b=spec['held_out']['near']))


def test_pairing_ignores_incomplete_pairs_and_preserves_seed():
    rows = [dict(seed=seed, layout=layout, mode=mode, success=ok, capped_seconds=10 if ok else 180,
                 actions=str(ok)) for seed, layout, mode, ok in [
        (1, 'near', 'baseline', False), (1, 'near', 'bailian', True),
        (2, 'near', 'baseline', True), (2, 'near', 'bailian', True),
        (2, 'wide', 'bailian', True), (1, 'wide', 'baseline', True)]]
    assert paired(rows, 'baseline') == dict(n=2, wins=1, ties=1, losses=0, difference_pp=50,
                                             capped_seconds_delta=-85, same_actions=1)
