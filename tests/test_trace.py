import json
from pathlib import Path

import httpx
import numpy as np
import pytest

from uav_search.trace import RPCProxy, emit, http_post


def events(root):
    return [json.loads(line) for path in root.glob('events_*.jsonl')
            for line in path.read_text().splitlines()]


def test_rpc_capture_preserves_binary_depth_and_future_behavior(tmp_path, monkeypatch):
    monkeypatch.setenv('APEX_TRACE_DIR', str(tmp_path))
    depth = [float(n)/7 for n in range(1024)]
    response = {'image_data_uint8': b'\x89PNG\x00\xff', 'image_data_float': depth}

    class Future:
        def join(self):
            return None

    class Client:
        def call(self, method, *args):
            assert method == 'simGetImages'
            return response

        def call_async(self, method, *args):
            assert method == 'moveToPosition'
            assert args == (1., 2., -10., 3.)
            return Future()

    proxy = RPCProxy(Client())
    assert proxy.call('simGetImages', []) is response
    assert proxy.call_async('moveToPosition', 1., 2., -10., 3.).join() is None
    captured = events(tmp_path)
    result = next(e['result'] for e in captured if e['kind'] == 'rpc_response')
    assert (tmp_path / result['image_data_uint8']['artifact']).read_bytes() == response['image_data_uint8']
    np.testing.assert_array_equal(np.load(tmp_path / result['image_data_float']['artifact'])['data'], depth)
    requests = {e['id'] for e in captured if e['kind'] == 'rpc_request'}
    assert all(e['request_id'] in requests for e in captured if 'request_id' in e)


def test_http_capture_keeps_exact_body_and_response_without_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv('APEX_TRACE_DIR', str(tmp_path))
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'private-test-key')
    body = {'messages': [{'role': 'user', 'content': 'data:image/png;base64,abcd'}]}
    raw = b'{"choices":[{"message":{"content":"ok"}}]}'

    def post(url, **kwargs):
        assert kwargs['headers']['Authorization'] == 'Bearer private-test-key'
        assert kwargs['json'] is body
        return httpx.Response(200, content=raw, headers={'x-request-id': 'provider-123'})

    monkeypatch.setattr(httpx, 'post', post)
    assert http_post('https://example.test/chat/completions', headers={
        'Authorization': 'Bearer private-test-key'}, json=body).content == raw
    captured = events(tmp_path)
    assert captured[0]['body'] == body
    assert (tmp_path / captured[1]['body']['artifact']).read_bytes() == raw
    assert captured[1]['request_id'] == captured[0]['id']
    assert 'private-test-key' not in json.dumps(captured)


def test_capture_is_opt_in_and_http_failures_remain_visible(tmp_path, monkeypatch):
    monkeypatch.delenv('APEX_TRACE_DIR', raising=False)
    assert emit('unused', tensor=np.zeros(2)) is None
    assert not list(tmp_path.iterdir())
    monkeypatch.setenv('APEX_TRACE_DIR', str(tmp_path))

    def fail(*args, **kwargs):
        raise httpx.ConnectError('unavailable')

    monkeypatch.setattr(httpx, 'post', fail)
    with pytest.raises(httpx.ConnectError):
        http_post('https://example.test', json={})
    assert [e['kind'] for e in events(tmp_path)] == ['http_request', 'http_error']
