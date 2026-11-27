import threading
import time

import pytest

from uav_search.async_verification import AsyncCandidateVerifier


def test_blocked_http_does_not_block_detection_and_preserves_capture_pose():
    release = threading.Event()
    def verify(*args):
        release.wait(3)
        return {'match':True,'confidence':.9}
    queue = AsyncCandidateVerifier(verify, workers=1)
    candidate = {'box':[1,2,3,4]}
    view = {'position':[10,20,-15]}
    try:
        assert queue.submit(None,candidate,view,'original-track','target',123.)
        started = time.monotonic()
        assert queue.poll() == []
        assert time.monotonic()-started < .2
        assert not queue.submit(None,candidate,view,'other-track','target',456.)
        release.set()
        deadline = time.monotonic()+2
        results = []
        while not results and time.monotonic()<deadline:
            results = queue.poll()
            time.sleep(.005)
        assert results[0]['view'] == view and results[0]['captured_at'] == 123
        assert results[0]['track'] == 'original-track'
        assert results[0]['verification']['match']
    finally:
        release.set()
        queue.close()


def test_background_authorization_errors_propagate():
    def verify(*args):
        raise RuntimeError('authorization HTTP 401')
    queue = AsyncCandidateVerifier(verify)
    try:
        queue.submit(None,{'box':[0,0,1,1]}, {},None,'target',0)
        time.sleep(.03)
        with pytest.raises(RuntimeError,match='authorization'):
            queue.poll()
    finally:
        queue.close()


def test_pending_queue_can_hold_candidates_while_workers_are_busy():
    release=threading.Event()
    queue=AsyncCandidateVerifier(lambda *args: release.wait(2),workers=1,capacity=3)
    try:
        for i in range(3):
            assert queue.submit(None,{'box':[0,0,1,1]}, {},None,'target',i)
        assert not queue.submit(None,{'box':[0,0,1,1]}, {},None,'target',4)
    finally:
        release.set();queue.close()


def test_negative_cache_allows_new_observing_perspective():
    from uav_search.async_verification import negative_cache_hit
    point=[1,2,3]
    entries=[(point,0,{'position':[0,0,-20],'yaw_deg':0})]
    assert negative_cache_hit(entries,point,{'position':[0,0,-20],'yaw_deg':2})
    assert not negative_cache_hit(entries,point,{'position':[6,0,-20],'yaw_deg':2})
    assert not negative_cache_hit(entries,point,{'position':[0,0,-20],'yaw_deg':45})


def test_observation_request_cannot_supply_target_confirmation(monkeypatch):
    import json
    import httpx
    from PIL import Image
    from uav_search import mission
    for key,value in [('QWEN_BASE_URL','https://example.invalid/v1'),('QWEN_MODEL','test'),('DASHSCOPE_API_KEY','test')]:
        monkeypatch.setenv(key,value)
    replies=iter([
        {'match':False,'confidence':.2,'reason':'Small unresolved box','needs_closer_view':False},
        {'inspect':True,'confidence':.9,'reason':'Acquire a closer view'}])
    def request(*args,**kwargs):
        return httpx.Response(200,json={'choices':[{'message':{'content':json.dumps(next(replies))}}]})
    monkeypatch.setattr(mission,'_verification_request',request)
    result=mission.verify_candidate(Image.new('RGB',(100,100)),[30,30,50,50],'green waste box',True,True)
    assert result['needs_closer_view'] and result['inspection_confidence']==.9
    assert result['match'] is False
    track=mission.CandidateTrack({'candidate_cluster_radius_m':8,'confirmation_baseline_m':6,
        'confirmation_heading_degrees':181,'confirmations_required':2,'verification_confidence':.75})
    assert not track.accept([0,0,0],{'position':[0,0,-20],'yaw_deg':0},result)
    assert track.views==[]
