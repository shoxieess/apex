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


def test_transport_outage_cannot_confirm_a_candidate(monkeypatch):
    import httpx
    from uav_search.mission import verify_candidate
    monkeypatch.setenv('QWEN_BASE_URL', 'https://example.invalid/v1')
    monkeypatch.setenv('QWEN_MODEL', 'test')
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'test')
    attempts = []
    def fail(*args, **kwargs):
        attempts.append(1)
        raise httpx.RemoteProtocolError('disconnected')
    monkeypatch.setattr(httpx, 'post', fail)
    monkeypatch.setattr('uav_search.mission.time.sleep', lambda _: None)
    result = verify_candidate(Image.new('RGB', (32, 32)), [2, 2, 30, 30], 'yellow board')
    assert len(attempts) == 3
    assert result['verification_error'] == 'transport_error'
    assert not result['match'] and not result['needs_closer_view']


def test_green_cue_proposes_weathered_box_without_marking_water_or_claiming_identity():
    image=Image.new('RGB',(128,128),(130,220,220))
    draw=ImageDraw.Draw(image)
    draw.rectangle((48,52,64,64),fill=(50,100,90))
    proposals=color_regions(image,'green')
    assert any(p['box'][0]<=48 and p['box'][2]>=64 and p['box'][1]<=52 and p['box'][3]>=64 for p in proposals)
    assert all(p['confidence']==0 and p['color_hint']=='green' for p in proposals)


def test_green_cue_needs_observation_request_and_cannot_supply_confirmation():
    from uav_search.mission import may_inspect_color_candidate,CandidateTrack
    from test_mission import PROFILE
    view={'position':[0,0,-27],'yaw_deg':0}
    candidate={'point':[30,0,-7],'proposal_source':'language_color_region','color_hint':'green','color_support':.25}
    verification={'match':False,'confidence':.95,'needs_closer_view':False}
    assert not may_inspect_color_candidate(candidate,view,verification)
    verification.update(needs_closer_view=True,inspection_confidence=.85)
    assert may_inspect_color_candidate(candidate,view,verification)
    track=CandidateTrack(PROFILE);track.should_inspect(candidate['point'],view)
    assert not track.accept(candidate['point'],view,verification)


def test_color_hypothesis_can_request_observation_but_cannot_confirm():
    from uav_search.mission import may_inspect_color_candidate, CandidateTrack
    from test_mission import PROFILE
    view = {'position': [0, 0, -22], 'yaw_deg': 0}
    candidate = {'point': [25, 0, 0], 'proposal_source': 'language_color_region', 'color_support': .6}
    rejected = {'match': False, 'confidence': .95, 'needs_closer_view': False}
    assert may_inspect_color_candidate(candidate, view, rejected)
    tracker = CandidateTrack(PROFILE)
    tracker.should_inspect(candidate['point'], view)
    assert not tracker.accept(candidate['point'], view, rejected)
    assert not tracker.views
    for changes in [{'point': [80, 0, 0]}, {'point': [10, 0, -20]}, {'color_support': .1},
                    {'proposal_source': 'grounding_dino'}]:
        assert not may_inspect_color_candidate(dict(candidate, **changes), view, rejected)
