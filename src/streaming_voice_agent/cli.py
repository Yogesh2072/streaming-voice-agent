"""Terminal voice agent: talk to the assistant through your microphone and speakers.

Concurrency model (see docs/how-it-works.md for a walkthrough):

* sounddevice runs the microphone and speaker callbacks on its own audio threads.
  They must be fast and never block, so they only move bytes in and out of
  thread-safe buffers.
* Everything else (Realtime WebSocket, LLM, TTS) runs as asyncio tasks on the
  main thread.
* `loop.call_soon_threadsafe` hands mic audio from the audio thread to asyncio;
  a `threading.Event` tells the mic thread whether the agent is speaking.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import threading
import time

import sounddevice as sd
from dotenv import load_dotenv
from openai import AsyncOpenAI

from . import __version__, realtime
from .audio_buffer import JitterBuffer
from .config import BYTES_PER_SAMPLE, MIC_CHUNK_SAMPLES, SAMPLE_RATE, Settings, require_api_key
from .pipeline import Reply, speak_reply


class StreamingPlayer:
    """An always-open speaker stream that plays PCM16 bytes as they arrive."""

    def __init__(self, prebuffer_bytes: int) -> None:
        self.buffer = JitterBuffer(prebuffer_bytes)
        self.underflows = 0  # the sound card missed a deadline
        # latency="high" asks for a larger hardware buffer; it adds a few tens of
        # milliseconds but makes playback robust to short pauses in Python.
        self._stream = sd.RawOutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            latency="high",
            callback=self._callback,
        )
        self._stream.start()

    def _callback(self, outdata, frames, _time, status) -> None:
        # Runs on the speaker thread: keep it short and non-blocking.
        if status.output_underflow:
            self.underflows += 1
        outdata[:] = self.buffer.read(frames * BYTES_PER_SAMPLE)

    async def drain(self) -> None:
        """Wait until everything queued has been played."""
        while self.buffer.busy():
            await asyncio.sleep(0.05)

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class TerminalAgent:
    def __init__(
        self, settings: Settings, client: AsyncOpenAI, api_key: str, barge_in: bool
    ) -> None:
        self.settings = settings
        self.client = client
        self.api_key = api_key
        self.barge_in = barge_in
        self.messages = [{"role": "system", "content": settings.system_prompt}]
        self.player = StreamingPlayer(settings.prebuffer_bytes)
        self.speaking = threading.Event()  # read by the mic thread
        self.mic_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.turns: asyncio.Queue[str] = asyncio.Queue()
        self.current: asyncio.Task | None = None
        self._live_line = False

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        mic = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=MIC_CHUNK_SAMPLES,
            callback=self._on_mic,
        )
        try:
            with mic:
                async with realtime.connect_transcription(self.api_key) as ws:
                    await ws.send(realtime.session_update_event(self.settings))
                    mode = "voice interruption on" if self.barge_in else "mic muted while speaking"
                    print(f"Listening. Speak any time ({mode}). Press Ctrl+C to quit.\n")
                    async with asyncio.TaskGroup() as tg:
                        tg.create_task(self._send_mic(ws))
                        tg.create_task(self._receive_transcripts(ws))
                        tg.create_task(self._agent_loop())
        finally:
            self.player.close()

    # ---- speech-to-text -------------------------------------------------------

    def _on_mic(self, indata, _frames, _time, _status) -> None:
        # Runs on the mic thread. asyncio objects are not thread-safe, so the chunk
        # is handed to the event loop instead of being queued directly.
        data = bytes(indata)
        if self.speaking.is_set() and not self.barge_in:
            data = bytes(len(data))  # send silence so the agent does not hear itself
        self.loop.call_soon_threadsafe(self.mic_queue.put_nowait, data)

    async def _send_mic(self, ws) -> None:
        while True:
            await ws.send(realtime.audio_append_event(await self.mic_queue.get()))

    async def _receive_transcripts(self, ws) -> None:
        async for raw in ws:
            event = json.loads(raw)
            kind = event["type"]
            if kind == realtime.SPEECH_STARTED:
                if self.barge_in and self.speaking.is_set():
                    self._interrupt()
            elif kind == realtime.TRANSCRIPT_DELTA:
                if not self._live_line:
                    print("You: ", end="", flush=True)
                    self._live_line = True
                print(event.get("delta") or "", end="", flush=True)
            elif kind == realtime.TRANSCRIPT_COMPLETED:
                text = event["transcript"].strip()
                if text and not self._live_line:
                    print(f"You: {text}", end="")
                if text or self._live_line:
                    print()
                self._live_line = False
                if text:
                    self.turns.put_nowait(text)
            elif kind == realtime.ERROR:
                print(f"\n[speech-to-text error] {event.get('error')}")
        raise ConnectionError("The Realtime transcription connection closed.")

    def _interrupt(self) -> None:
        if self.current and not self.current.done():
            self.current.cancel()
        self.player.buffer.clear()
        print("\n[interrupted]")

    # ---- replies --------------------------------------------------------------

    async def _agent_loop(self) -> None:
        while True:
            text = await self.turns.get()
            self.current = asyncio.create_task(self._respond(text))
            await asyncio.wait({self.current})  # does not raise if it was cancelled

    async def _respond(self, user_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})
        self.speaking.set()
        started = time.perf_counter()
        reply = Reply()

        async def on_text(delta: str) -> None:
            print(delta, end="", flush=True)

        async def on_audio(pcm: bytes) -> None:
            self.player.buffer.write(pcm)

        print("AI: ", end="", flush=True)
        try:
            await speak_reply(
                self.client,
                self.settings,
                self.messages,
                reply,
                on_text=on_text,
                on_audio=on_audio,
            )
            print()
            if reply.first_audio_at is not None:
                latency = reply.first_audio_at - started
                print(f"   first audio {latency:.2f}s after you stopped speaking")
            self.player.buffer.finish()
            await self.player.drain()
            await asyncio.sleep(self.settings.echo_tail_s)
            self._report_glitches()
        except Exception as exc:  # API or network errors; cancellation passes through
            self.player.buffer.clear()
            print(f"\n[error] {exc!r}")
        finally:
            if reply.text:  # keep partial replies so the conversation stays coherent
                self.messages.append({"role": "assistant", "content": reply.text})
            self.speaking.clear()

    def _report_glitches(self) -> None:
        underflows, dry_outs = self.player.underflows, self.player.buffer.dry_outs
        if underflows or dry_outs:
            print(
                f"   audio glitches: {underflows} sound-card underflows, "
                f"{dry_outs} buffer dry-outs (network slower than playback)"
            )
        self.player.underflows = self.player.buffer.dry_outs = 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="voice-agent",
        description="Talk to a low-latency voice assistant in your terminal.",
    )
    parser.add_argument(
        "--barge-in",
        action="store_true",
        default=os.getenv("VOICE_AGENT_BARGE_IN") == "1",
        help="keep the mic open while the agent speaks so you can interrupt it "
        "(use headphones, or the agent will hear itself)",
    )
    parser.add_argument("--voice", help="TTS voice, e.g. alloy, coral, verse")
    parser.add_argument("--llm-model", help="chat model used for replies")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    api_key = require_api_key()

    settings = Settings.from_env()
    overrides = {"tts_voice": args.voice, "llm_model": args.llm_model}
    settings = dataclasses.replace(settings, **{k: v for k, v in overrides.items() if v})

    agent = TerminalAgent(settings, AsyncOpenAI(api_key=api_key), api_key, args.barge_in)
    try:
        asyncio.run(agent.run())
    except KeyboardInterrupt:
        print("\nBye!")


if __name__ == "__main__":
    main()
