"""End-to-end test of the reply pipeline with a fake OpenAI client."""

import asyncio
from types import SimpleNamespace

from streaming_voice_agent.config import Settings
from streaming_voice_agent.pipeline import Reply, speak_reply

AUDIO_PER_SENTENCE = b"\x10\x00" * 5000  # 10,000 bytes of non-silent PCM16


class FakeCompletions:
    def __init__(self, text: str):
        self.text = text

    async def create(self, **kwargs):
        assert kwargs["stream"] is True

        async def tokens():
            yield SimpleNamespace(choices=[])  # e.g. a usage-only chunk
            for ch in self.text:
                delta = SimpleNamespace(content=ch)
                yield SimpleNamespace(choices=[SimpleNamespace(delta=delta)])

        return tokens()


class FakeSpeechResponse:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def iter_bytes(self, chunk_size: int):
        for i in range(0, len(AUDIO_PER_SENTENCE), chunk_size):
            yield AUDIO_PER_SENTENCE[i : i + chunk_size]


class FakeSpeech:
    def __init__(self):
        self.inputs: list[str] = []
        self.with_streaming_response = self

    def create(self, **kwargs):
        assert kwargs["response_format"] == "pcm"
        self.inputs.append(kwargs["input"])
        return FakeSpeechResponse()


def fake_client(text: str):
    speech = FakeSpeech()
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions(text)),
        audio=SimpleNamespace(speech=speech),
    )
    return client, speech


def test_reply_streams_text_and_speaks_each_chunk():
    text = "Tea is a popular drink enjoyed around the world. It comes in many varieties!"
    client, speech = fake_client(text)
    reply, streamed_text, audio = Reply(), [], bytearray()
    first_audio_calls = 0

    async def on_text(delta):
        streamed_text.append(delta)

    async def on_audio(pcm):
        audio.extend(pcm)

    async def on_first_audio():
        nonlocal first_audio_calls
        first_audio_calls += 1

    asyncio.run(
        speak_reply(
            client,
            Settings(),
            [{"role": "user", "content": "Tell me about tea"}],
            reply,
            on_text=on_text,
            on_audio=on_audio,
            on_first_audio=on_first_audio,
        )
    )

    assert "".join(streamed_text) == text
    assert reply.text == text
    assert speech.inputs == [
        "Tea is a popular drink enjoyed around the world.",
        "It comes in many varieties!",
    ]
    assert len(audio) == reply.audio_bytes == 2 * len(AUDIO_PER_SENTENCE)
    assert first_audio_calls == 1
    assert reply.first_audio_at is not None
