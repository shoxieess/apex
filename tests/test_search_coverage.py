import numpy as np

from uav_search.search_coverage import coverage_goals, guided_step_distance


def test_coverage_is_relative_to_start_and_covers_all_bearings_without_target_annotations():
    origin = np.array([0.,0.,-20.])
    start = np.array([123.,-57.,-13.8])
    first = coverage_goals(origin)
    translated = coverage_goals(start)
    assert len(first)==16
    for a,b in zip(first,translated):
        np.testing.assert_allclose(np.array(b['point'])-start,np.array(a['point'])-origin,atol=1e-12)
        assert np.linalg.norm(np.array(b['point'])[:2]-start[:2])<90
    offsets = np.array([g['point'][:2] for g in first[:8]])
    assert offsets[:,0].min()<0<offsets[:,0].max()
    assert offsets[:,1].min()<0<offsets[:,1].max()


def test_guided_motion_cannot_spin_on_sub_tolerance_destinations():
    assert guided_step_distance(3.32,3)==5
    assert guided_step_distance(13.2,12)==5
    assert guided_step_distance(60,3)==10
