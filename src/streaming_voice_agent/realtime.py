"""Streaming speech-to-text over the OpenAI Realtime API (transcription mode).

The client sends microphone audio continuously over a WebSocket. The server runs
voice activity detection (VAD), streams partial transcripts while the user is
talking, and emits a final transcript when they stop.
"""

from __future__ import annotations

import base64
import json

import websockets

from .config import SAMPLE_RATE, Settings

REALTIME_TRANSCRIPTION_URL = "wss://api.openai.com/v1/realtime?intent=transcription"

# Server events this project reacts to.
SPEECH_STARTED = "input_audio_buffer.speech_started"
TRANSCRIPT_DELTA = "conversation.item.input_audio_transcription.delta"
TRANSCRIPT_COMPLETED = "conversation.item.input_audio_transcription.completed"
ERROR = "error"


def connect_transcription(api_key: str):
    """Open a Realtime transcription WebSocket (use with `async with`)."""
    return websockets.connect(
        REALTIME_TRANSCRIPTION_URL,
        additional_headers={"Authorization": f"Bearer {api_key}"},
    )


def session_update_event(settings: Settings) -> str:
    """The first message to send: configures audio format, model and turn detection."""
    return json.dumps(
        {
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                        "transcription": {
                            "model": settings.stt_model,
                            "language": settings.stt_language,
                        },
                        "turn_detection": {
                            "type": "server_vad",
                            "silence_duration_ms": settings.vad_silence_ms,
                        },
                        "noise_reduction": {"type": "near_field"},
                    }
                },
            },
        }
    )


def audio_append_event(pcm: bytes) -> str:
    """Wrap a chunk of PCM16 audio in an `input_audio_buffer.append` event."""
    return json.dumps(
        {"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}
    )
