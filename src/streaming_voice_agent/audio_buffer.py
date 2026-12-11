"""A thread-safe jitter buffer that feeds a real-time audio callback."""

from __future__ import annotations

import threading
from collections import deque


class JitterBuffer:
    """FIFO of PCM bytes, written by the event loop and read by an audio thread.

    Network audio arrives in bursts while the sound card consumes it at a fixed
    rate. To avoid cutting words in half when the network briefly falls behind,
    playback only starts (or resumes after running dry) once `prebuffer_bytes`
    are queued. Calling `finish()` marks the end of a reply so a short tail is
    played even if it is below the threshold.

    `write`, `finish` and `clear` are called from the main thread; `read` is
    called from the audio callback thread. A lock guards all shared state, and
    `read` never blocks on I/O, so it is safe to call from a real-time callback.
    """

    def __init__(self, prebuffer_bytes: int) -> None:
        self.prebuffer_bytes = prebuffer_bytes
        self.dry_outs = 0  # times audio ran out mid-reply (network slower than playback)
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self._playing = False
        self._eos = False
        self._lock = threading.Lock()

    def write(self, data: bytes) -> None:
        with self._lock:
            self._chunks.append(data)
            self._size += len(data)
            self._eos = False

    def finish(self) -> None:
        """Mark the end of the current reply: play out everything that is left."""
        with self._lock:
            self._eos = True

    def clear(self) -> None:
        """Drop all queued audio immediately (used for interruptions)."""
        with self._lock:
            self._chunks.clear()
            self._size = 0
            self._playing = False

    def busy(self) -> bool:
        with self._lock:
            return self._size > 0

    def read(self, n: int) -> bytes:
        """Return exactly `n` bytes, padded with silence when not enough is queued."""
        with self._lock:
            if not self._playing:
                if self._size >= self.prebuffer_bytes or (self._eos and self._size > 0):
                    self._playing = True
                else:
                    return bytes(n)

            out = bytearray()
            while len(out) < n and self._chunks:
                chunk = self._chunks[0]
                take = n - len(out)
                if len(chunk) <= take:
                    out += chunk
                    self._chunks.popleft()
                else:
                    out += chunk[:take]
                    self._chunks[0] = chunk[take:]
            self._size -= len(out)

            if len(out) < n:
                # Ran dry: refill the safety buffer before resuming, so the listener
                # hears one clean pause instead of many choppy gaps.
                self._playing = False
                if not self._eos:
                    self.dry_outs += 1
                out += bytes(n - len(out))
            return bytes(out)
