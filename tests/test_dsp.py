import numpy as np

from streaming_voice_agent.dsp import fade


def tone(n: int, value: int = 10_000) -> bytes:
    return (np.ones(n, dtype=np.int16) * value).tobytes()


def samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16)


def test_fade_in_and_out_start_and_end_at_silence():
    out = samples(fade(tone(1000), fade_in=True, fade_out=True, samples=100))
    assert out[0] == 0
    assert out[-1] == 0
    assert out[500] == 10_000  # middle untouched
    assert 0 < out[50] < 10_000  # ramping


def test_fade_only_touches_requested_end():
    out = samples(fade(tone(1000), fade_in=True, fade_out=False, samples=100))
    assert out[0] == 0
    assert out[-1] == 10_000


def test_trailing_odd_byte_is_preserved():
    pcm = tone(10) + b"\x07"
    out = fade(pcm, fade_in=True, fade_out=True, samples=4)
    assert len(out) == len(pcm)
    assert out[-1:] == b"\x07"


def test_empty_input_is_returned_unchanged():
    assert fade(b"", True, True) == b""
    assert fade(b"\x01", True, True) == b"\x01"
