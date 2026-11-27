import json

import airsim
import numpy as np
import pytest

from uav_search.visual_localization import parse_regions, ground_regions


def test_only_valid_visible_region_hypotheses_are_grounded():
    regions = parse_regions(json.dumps({'candidates':[
        {'box_1000':[400,400,600,600], 'confidence':.8, 'reason':'visible box'},
        {'box_1000':[-1,100,400,400], 'confidence':.9},
        {'box_1000':[600,400,400,600], 'confidence':.9}]}), (1024,1024))
    assert len(regions) == 1
    position = airsim.Vector3r(10,20,-20)
    depth = np.full((256,256),30.)
    result = ground_regions(regions, (1024,1024), depth, 60, position, airsim.Quaternionr(), 'Dumpster')
    np.testing.assert_allclose(result[0]['point'], [40,20,-20])
    assert result[0]['proposal_source'] == 'vlm_image_region'
    assert 'match' not in result[0]
    assert not ground_regions(regions, (1024,1024), np.full_like(depth,np.nan),60,position,airsim.Quaternionr(),'Dumpster')


def test_region_schema_does_not_invent_a_missing_candidate():
    assert parse_regions('{"candidates":[]}', (1024,1024)) == []
    with pytest.raises(ValueError):
        parse_regions('{"target":[1,2,3]}', (1024,1024))


def test_malformed_candidate_entries_do_not_kill_the_search():
    assert parse_regions(json.dumps({'candidates':[
        [100,200,300,400], {'box_1000':'invalid','confidence':.9},
        {'box_1000':[100,200,300,400],'confidence':None}]}),(1024,1024))==[]
    with pytest.raises(ValueError):
        parse_regions(None,(1024,1024))


def test_overlapping_multiscale_views_cover_entire_image():
    from PIL import Image
    from uav_search.visual_localization import image_views
    image=Image.new('RGB',(100,80))
    views=image_views(image)
    assert len(views)==5 and views[0][0] is image
    coverage=np.zeros((80,100),dtype=bool)
    for crop,x,y in views[1:]:
        coverage[y:y+crop.height,x:x+crop.width]=True
    assert coverage.all()


def test_tile_boxes_return_to_full_image_and_duplicates_are_suppressed():
    from uav_search.visual_localization import merge_regions
    a={'box':[10,10,30,30],'confidence':.8}
    b={'box':[50,30,70,50],'confidence':.9}
    result=merge_regions([([a],40,20),([b],0,0)])
    assert result==[b]


def test_depth_span_is_invariant_to_image_resolution():
    from uav_search.visual_candidates import apparent_box_extent
    np.testing.assert_allclose(apparent_box_extent([10,20,50,50],(1000,800),50,90),[4,3])
    np.testing.assert_allclose(apparent_box_extent([20,40,100,100],(2000,1600),50,90),[4,3])
