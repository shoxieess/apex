"""Opt-in application boundary capture, shared by spawned workers and threads.

JSONL files use the host monotonic clock. Binary payloads live in artifacts/;
references retain hashes, shapes and dtypes. This captures application payloads,
not encrypted network packets, and deliberately omits authorization headers.
"""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

import numpy as np


def enabled():
    return bool(os.getenv('APEX_TRACE_DIR'))


def _root():
    root = Path(os.environ['APEX_TRACE_DIR'])
    (root / 'artifacts').mkdir(parents=True, exist_ok=True)
    return root


def capture_provenance(output):
    """Snapshot executable inputs before launch; never include local credentials."""
    from uav_search import config
    output = Path(output)
    sources = (list((config.ROOT / 'uav_search').glob('*.py'))
               + list((config.ROOT / 'scripts').glob('*.py'))
               + list((config.ROOT / 'scripts').glob('*.sh'))
               + list((config.ROOT / 'configs').glob('*.json'))
               + [config.ROOT / name for name in ('settings.json', 'pyproject.toml', 'uv.lock')])
    manifest = {}
    for path in sources:
        relative = path.relative_to(config.ROOT)
        destination = output / 'source_snapshot' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        manifest[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in map(Path, (config.ACTION_MODEL_PATH, config.STATS_PATH,
                          str(Path(config.DINO_MODEL_DIR) / 'model.safetensors'),
                          str(Path(config.SAM_MODEL_DIR) / 'model.safetensors'))):
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024*1024), b''):
                digest.update(block)
        manifest[str(path.relative_to(config.ROOT))] = digest.hexdigest()
    (output / 'source_manifest.json').write_text(json.dumps(manifest, indent=2))


def _pack(value):
    if isinstance(value, np.ndarray):
        digest = hashlib.sha256(value.dtype.str.encode() + str(value.shape).encode() + value.tobytes()).hexdigest()
        relative = f'artifacts/{digest}.npz'
        path = _root() / relative
        if not path.exists():
            temporary = path.with_name(uuid.uuid4().hex + '.npz')
            np.savez_compressed(temporary, data=value)
            temporary.replace(path)
        return {'artifact': relative, 'array_sha256': digest,
                'dtype': str(value.dtype), 'shape': list(value.shape)}
    if isinstance(value, bytes):
        digest = hashlib.sha256(value).hexdigest()
        suffix = '.png' if value.startswith(b'\x89PNG') else '.bin'
        relative = f'artifacts/{digest}{suffix}'
        path = _root() / relative
        if not path.exists():
            temporary = path.with_name(uuid.uuid4().hex + suffix)
            temporary.write_bytes(value)
            temporary.replace(path)
        return {'artifact': relative, 'sha256': digest, 'bytes': len(value)}
    if hasattr(value, 'to_msgpack'):
        return _pack(value.to_msgpack())
    if isinstance(value, dict):
        return {str(k): _pack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 512 and isinstance(value[0], (int, float, bool)):
            return _pack(np.asarray(value))
        return [_pack(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def emit(kind, **data):
    if not enabled():
        return None
    identifier = uuid.uuid4().hex
    event = {'id': identifier, 'kind': kind, 'time': time.monotonic(),
             'wall_time_ns': time.time_ns(), 'pid': os.getpid(),
             'process': multiprocessing.current_process().name,
             'thread': threading.current_thread().name, **_pack(data)}
    line = (json.dumps(event, ensure_ascii=False) + '\n').encode()
    # Each thread owns a stream, including background verification and telemetry.
    stream = _root() / f'events_{os.getpid()}_{threading.get_ident()}.jsonl'
    with stream.open('ab') as handle:
        handle.write(line)
    return identifier


def http_post(url, **kwargs):
    import httpx
    if not enabled():
        return httpx.post(url, **kwargs)
    request_id = emit('http_request', method='POST', url=url, body=kwargs.get('json'),
                      headers={'Content-Type': 'application/json'}, authorization='omitted')
    started = time.monotonic()
    try:
        response = httpx.post(url, **kwargs)
    except Exception as exc:
        key = os.getenv('DASHSCOPE_API_KEY', '')
        message = str(exc).replace(key, '[REDACTED]') if key else str(exc)
        emit('http_error', request_id=request_id, elapsed_s=time.monotonic()-started,
             error_type=type(exc).__name__, message=message)
        raise
    emit('http_response', request_id=request_id, status_code=response.status_code,
         elapsed_s=time.monotonic()-started, body=response.content,
         headers={k: v for k, v in response.headers.items()
                  if k.lower() in {'content-type', 'x-request-id', 'request-id'}})
    return response


class _Future:
    def __init__(self, future, request_id, started):
        self.future, self.request_id, self.started = future, request_id, started

    def join(self, *args, **kwargs):
        return self._finish('join', *args, **kwargs)

    def get(self, *args, **kwargs):
        return self._finish('get', *args, **kwargs)

    def _finish(self, method, *args, **kwargs):
        try:
            result = getattr(self.future, method)(*args, **kwargs)
        except Exception as exc:
            emit('rpc_error', request_id=self.request_id, error_type=type(exc).__name__, message=str(exc))
            raise
        emit('rpc_completed', request_id=self.request_id, wait_method=method,
             elapsed_s=time.monotonic()-self.started, result=result)
        return result

    def __getattr__(self, name):
        return getattr(self.future, name)


class RPCProxy:
    """Wrap the msgpack client, preserving AirSim API behavior and results."""
    def __init__(self, client):
        self.client = client

    def call(self, method, *args, **kwargs):
        request_id = emit('rpc_request', method=method, args=args, kwargs=kwargs)
        started = time.monotonic()
        try:
            result = self.client.call(method, *args, **kwargs)
        except Exception as exc:
            emit('rpc_error', request_id=request_id, error_type=type(exc).__name__, message=str(exc))
            raise
        emit('rpc_response', request_id=request_id, elapsed_s=time.monotonic()-started, result=result)
        return result

    def call_async(self, method, *args, **kwargs):
        request_id = emit('rpc_request', method=method, args=args, kwargs=kwargs, asynchronous=True)
        started = time.monotonic()
        try:
            future = self.client.call_async(method, *args, **kwargs)
        except Exception as exc:
            emit('rpc_error', request_id=request_id, error_type=type(exc).__name__, message=str(exc))
            raise
        return _Future(future, request_id, started)

    def __getattr__(self, name):
        return getattr(self.client, name)
