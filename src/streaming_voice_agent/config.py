"""Settings shared by the terminal and web agents.

Every setting can be overridden with an environment variable (or a `.env` file),
prefixed with `VOICE_AGENT_`, e.g. `VOICE_AGENT_TTS_VOICE=alloy`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields

# Audio format used end to end: OpenAI Realtime input and TTS "pcm" output are
# both 16-bit signed little-endian, 24 kHz, mono.
SAMPLE_RATE = 24_000
BYTES_PER_SAMPLE = 2
BYTES_PER_SECOND = SAMPLE_RATE * BYTES_PER_SAMPLE
MIC_CHUNK_SAMPLES = 2_400  # 100 ms of audio per message sent to the STT service

ENV_PREFIX = "VOICE_AGENT_"

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. You receive a transcript of what the user said. "
    "Everything you write is converted to speech, so reply in short, natural spoken "
    "sentences. Do not use markdown, lists, emojis or code."
)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration. Defaults are tuned for low latency."""

    stt_model: str = "gpt-4o-transcribe"
    stt_language: str = "en"
    llm_model: str = "gpt-4.1-mini"
    tts_model: str = "gpt-4o-mini-tts"
    tts_voice: str = "coral"
    tts_instructions: str = "Speak in a warm, cheerful and friendly tone."
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    vad_silence_ms: int = 600  # silence that ends the user's turn
    min_tts_chars: int = 40  # merge shorter sentences before sending them to TTS
    prebuffer_ms: int = 250  # audio buffered before playback starts or resumes
    echo_tail_s: float = 0.4  # keep the mic muted this long after playback ends

    @property
    def prebuffer_bytes(self) -> int:
        return int(self.prebuffer_ms / 1000 * SAMPLE_RATE) * BYTES_PER_SAMPLE

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from `VOICE_AGENT_*` environment variables."""
        values = {}
        for f in fields(cls):
            raw = os.getenv(ENV_PREFIX + f.name.upper())
            if raw is not None:
                values[f.name] = type(getattr(cls(), f.name))(raw)
        return cls(**values)


def require_api_key() -> str:
    """Return OPENAI_API_KEY or exit with a helpful message."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise SystemExit(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export OPENAI_API_KEY in your shell."
        )
    return key
