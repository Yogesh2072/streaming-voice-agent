from streaming_voice_agent.audio_buffer import JitterBuffer

SILENCE = b"\x00"


def test_waits_for_prebuffer_before_playing():
    buf = JitterBuffer(prebuffer_bytes=100)
    buf.write(b"\x01" * 50)
    assert buf.read(10) == SILENCE * 10  # still filling
    buf.write(b"\x01" * 50)
    assert buf.read(10) == b"\x01" * 10  # threshold reached


def test_running_dry_mid_reply_rebuffers_and_is_counted():
    buf = JitterBuffer(prebuffer_bytes=20)
    buf.write(b"\x01" * 20)
    assert buf.read(16) == b"\x01" * 16
    assert buf.read(16) == b"\x01" * 4 + SILENCE * 12  # ran dry
    assert buf.dry_outs == 1
    buf.write(b"\x02" * 10)
    assert buf.read(4) == SILENCE * 4  # refilling the safety buffer again


def test_finish_plays_a_short_tail_and_is_not_a_glitch():
    buf = JitterBuffer(prebuffer_bytes=1000)
    buf.write(b"\x03" * 6)
    assert buf.read(4) == SILENCE * 4
    buf.finish()
    assert buf.read(8) == b"\x03" * 6 + SILENCE * 2
    assert buf.dry_outs == 0
    assert not buf.busy()


def test_reads_span_chunk_boundaries_in_order():
    buf = JitterBuffer(prebuffer_bytes=0)
    for b in (b"ab", b"cde", b"f"):
        buf.write(b)
    assert buf.read(4) == b"abcd"
    assert buf.read(2) == b"ef"


def test_clear_drops_everything():
    buf = JitterBuffer(prebuffer_bytes=0)
    buf.write(b"\x01" * 100)
    buf.clear()
    assert not buf.busy()
    assert buf.read(4) == SILENCE * 4
