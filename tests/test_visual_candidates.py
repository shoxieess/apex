from PIL import Image, ImageDraw

from uav_search.visual_candidates import color_regions


def test_language_color_proposes_region_without_claiming_detector_confidence():
    image = Image.new('RGB', (128, 128), 'white')
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 40, 55, 60), fill='yellow')
    draw.rectangle((5, 5, 10, 25), fill='red')
    proposals = color_regions(image, 'yellow')
    assert proposals
    box = proposals[0]['box']
    assert box[0] <= 50 and box[1] <= 40 and box[2] >= 55 and box[3] >= 60
    assert proposals[0]['confidence'] == 0
    assert proposals[0]['proposal_source'] == 'language_color_region'
    assert not color_regions(image, None)


def test_green_cue_proposes_weathered_box_without_marking_water_or_claiming_identity():
    image=Image.new('RGB',(128,128),(130,220,220))
    draw=ImageDraw.Draw(image)
    draw.rectangle((48,52,64,64),fill=(50,100,90))
    proposals=color_regions(image,'green')
    assert any(p['box'][0]<=48 and p['box'][2]>=64 and p['box'][1]<=52 and p['box'][3]>=64 for p in proposals)
    assert all(p['confidence']==0 and p['color_hint']=='green' for p in proposals)


def test_green_cue_needs_depth_support_to_request_observation():
    from uav_search.mission import can_confirm_detection, may_inspect_color_candidate

    view = {'position': [0, 0, -27], 'yaw_deg': 0}
    candidate = {'point': [30, 0, -7], 'proposal_source': 'language_color_region',
                 'color_hint': 'green', 'color_support': .25}
    assert not may_inspect_color_candidate(candidate, view)
    candidate['depth_wall_support'] = {'vertical_pixels': 3}
    assert may_inspect_color_candidate(candidate, view)
    assert not can_confirm_detection(candidate, retained_depth_walls=True, require_depth_walls=True)


def test_only_fresh_grounded_detections_can_supply_confirmation():
    from uav_search.mission import can_confirm_detection, may_inspect_color_candidate

    view = {'position': [0, 0, -22], 'yaw_deg': 0}
    candidate = {'point': [25, 0, 0], 'proposal_source': 'language_color_region', 'color_support': .6}
    assert may_inspect_color_candidate(candidate, view)
    for source in ['language_color_region', 'vlm_image_region', 'tracked_rgbd_candidate']:
        assert not can_confirm_detection(dict(candidate, confidence=.8, proposal_source=source), True, False)
    detector_result = dict(candidate, confidence=.8, proposal_source='grounding_dino')
    assert can_confirm_detection(detector_result, False, False)
    assert not can_confirm_detection(detector_result, False, True)
    assert can_confirm_detection(detector_result, True, True)
    for changes in [{'point': [80, 0, 0]}, {'point': [10, 0, -20]}, {'color_support': .1},
                    {'proposal_source': 'grounding_dino'}]:
        assert not may_inspect_color_candidate(dict(candidate, **changes), view)
