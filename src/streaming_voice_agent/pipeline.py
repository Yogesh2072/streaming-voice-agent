"""The reply pipeline: streaming LLM text -> sentence chunks -> streaming TTS audio.

Two tasks run concurrently and are connected by a queue:

    producer: LLM tokens --(SentenceChunker)--> [sentences queue]
    consumer: [sentences queue] --> TTS --> faded PCM16 audio --> on_audio()

so the first sentence is being spoken while the LLM is still writing the rest.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any

from .chunking import SentenceChunker
from .config import Settings
from .dsp import fade

TextCallback = Callable[[str], Awaitable[None]]
AudioCallback = Callable[[bytes], Awaitable[None]]


@dataclass
class Reply:
    """What has been produced so far. Still readable if the reply is interrupted."""

    parts: list[str] = field(default_factory=list)
    audio_bytes: int = 0
    first_audio_at: float | None = None  # time.perf_counter() of the first audio chunk

    @property
    def text(self) -> str:
        return "".join(self.parts).strip()


async def stream_speech(
    client: Any, settings: Settings, text: str, chunk_size: int = 4096
) -> AsyncIterator[bytes]:
    """Yield PCM16 audio for `text` as it is synthesised, faded in and out.

    One chunk is always held back, because the last chunk (which gets the
    fade-out) is only known once the stream ends.
    """
    async with client.audio.speech.with_streaming_response.create(
        model=settings.tts_model,
        voice=settings.tts_voice,
        instructions=settings.tts_instructions,
        input=text,
        response_format="pcm",
    ) as response:
        held: bytes | None = None
        first = True
        async for chunk in response.iter_bytes(chunk_size=chunk_size):
            if held is not None:
                yield fade(held, fade_in=True, fade_out=False) if first else held
                first = False
            held = chunk
        if held is not None:
            yield fade(held, fade_in=first, fade_out=True)


async def speak_reply(
    client: Any,
    settings: Settings,
    messages: list[dict[str, str]],
    reply: Reply,
    *,
    on_text: TextCallback,
    on_audio: AudioCallback,
    on_first_audio: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Generate a reply to `messages`, streaming its text and audio to the callbacks.

    `reply` is filled in as the reply streams, so the caller can still read the
    partial text if this coroutine is cancelled (e.g. the user interrupts).
    """
    sentences: asyncio.Queue[str | None] = asyncio.Queue()

    async def produce() -> None:
        chunker = SentenceChunker(settings.min_tts_chars)
        stream = await client.chat.completions.create(
            model=settings.llm_model, messages=messages, stream=True
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if not delta:
                continue
            reply.parts.append(delta)
            await on_text(delta)
            for sentence in chunker.feed(delta):
                await sentences.put(sentence)
        if rest := chunker.flush():
            await sentences.put(rest)
        await sentences.put(None)  # end of reply

    async def consume() -> None:
        while (sentence := await sentences.get()) is not None:
            async with aclosing(stream_speech(client, settings, sentence)) as audio:
                async for pcm in audio:
                    if reply.first_audio_at is None:
                        reply.first_audio_at = time.perf_counter()
                        if on_first_audio:
                            await on_first_audio()
                    reply.audio_bytes += len(pcm)
                    await on_audio(pcm)

    async with asyncio.TaskGroup() as tg:
        tg.create_task(produce())
        tg.create_task(consume())
