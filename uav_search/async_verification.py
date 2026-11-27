"""Bounded background appearance checks; flight and detection never await HTTP."""
from concurrent.futures import ThreadPoolExecutor
import time
import math


class AsyncCandidateVerifier:
    def __init__(self, verify, workers=2, capacity=None, use_sensor_context=False):
        self.verify = verify
        self.use_sensor_context=use_sensor_context
        self.capacity = max(workers, capacity or workers)
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='appearance')
        self.pending = []

    def submit(self, image, candidate, view, track, description, captured_at):
        if len(self.pending) >= self.capacity:
            return False
        metadata = {'image': image, 'candidate': candidate, 'view': view,
                    'track': track, 'captured_at': captured_at, 'queued_at': time.monotonic()}
        kwargs={'sensor_context':candidate.get('verification_sensor_context')} if self.use_sensor_context else {}
        future = self.executor.submit(self.verify, image, candidate['box'], description,**kwargs)
        self.pending.append((future, metadata))
        return True

    def poll(self):
        completed, remaining = [], []
        for future, metadata in self.pending:
            if future.done():
                completed.append(dict(metadata, verification=future.result()))
            else:
                remaining.append((future, metadata))
        self.pending = remaining
        return completed

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)


def negative_cache_hit(entries, point, view):
    """A rejection suppresses repeat frames, not a new observing perspective."""
    return any(math.dist(point,old_point)<1.5
               and math.dist(view['position'],old_view['position'])<3
               and abs((view['yaw_deg']-old_view['yaw_deg']+180)%360-180)<20
               for old_point,_,old_view in entries)
