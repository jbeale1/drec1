"""Sample ring buffer between the receiver's USB callback and the GUI thread."""

import bisect
import threading
import time
from collections import deque

import numpy as np


class RingBuffer:
    """Single-producer (USB callback) / single-consumer (GUI) complex buffer."""

    def __init__(self, size):
        self.size = size
        self.buf = np.zeros(size, dtype=np.complex64)
        self.total = 0            # absolute number of samples written
        self.dropped = 0          # from the driver
        self.pushes = deque(maxlen=50000)   # (total after the push, time.time() at the push)
        self.lock = threading.Lock()

    def push(self, x):
        n = len(x)
        if n == 0:
            return
        with self.lock:
            if n > self.size:
                x = x[-self.size:]
                n = self.size
            w = self.total % self.size
            first = min(n, self.size - w)
            self.buf[w:w + first] = x[:first]
            if n > first:
                self.buf[:n - first] = x[first:]
            self.total += n
            self.pushes.append((self.total, time.time()))

    def read(self, start, count):
        """Copy absolute range [start, start+count). Returns None if overwritten."""
        with self.lock:
            if self.total - start > self.size:
                return None
            s = start % self.size
            first = min(count, self.size - s)
            out = np.empty(count, dtype=np.complex64)
            out[:first] = self.buf[s:s + first]
            if count > first:
                out[first:] = self.buf[:count - first]
            return out

    def wall_at(self, sample, rate):
        """Wall-clock time (time.time()) at which absolute sample index `sample` reached the ring. The
        last sample of each USB block arrived at that block's push time, and earlier samples are spaced at
        the sample rate. None if the sample is newer than every push record."""
        with self.lock:
            recs = list(self.pushes)
        i = bisect.bisect_left([r[0] for r in recs], sample)
        if i >= len(recs):
            return None
        total_after, t_push = recs[i]
        return t_push - (total_after - sample) / rate
