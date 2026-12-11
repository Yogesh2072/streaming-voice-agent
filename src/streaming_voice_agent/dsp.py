"""Small audio-processing helpers for PCM16 data."""

from __future__ import annotations

import numpy as np

from .config import SAMPLE_RATE

DEFAULT_FADE_SAMPLES = int(0.005 * SAMPLE_RATE)  # 5 ms


def fade(
    pcm: bytes,
    fade_in: bool,
    fade_out: bool,
    samples: int = DEFAULT_FADE_SAMPLES,
) -> bytes:
    """Ramp the volume up at the start and/or down at the end of a PCM16 clip.

    A waveform that jumps abruptly between silence and sound is heard as a click.
    Separately synthesised sentences are joined back to back, so each one is
    faded in and out over a few milliseconds to make the joins inaudible.

    A trailing odd byte (half a sample split across network chunks) is kept as-is.
    """
    even = len(pcm) // 2 * 2
    audio = np.frombuffer(pcm[:even], dtype=np.int16).astype(np.float32)
    n = min(samples, len(audio))
    if n == 0:
        return pcm
    if fade_in:
        audio[:n] *= np.linspace(0.0, 1.0, n)
    if fade_out:
        audio[-n:] *= np.linspace(1.0, 0.0, n)
    return audio.astype(np.int16).tobytes() + pcm[even:]
