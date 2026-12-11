"""Browser version of the voice agent.

The browser captures the microphone, plays audio and renders the chat. This
server relays between the browser and OpenAI, so the API key never leaves the
server. Each browser tab gets its own WebSocket and conversation.

WebSocket protocol (`/ws`):

    browser -> server
        binary                           100 ms of mic audio (PCM16, 24 kHz, mono)
        {"type": "text", "text": str}    a typed message (skips speech-to-text)
        {"type": "config", "barge_in": bool}
        {"type": "interrupt"}            stop the current reply
        {"type": "playback_done"}        the browser finished playing the reply

    server -> browser
        binary                           TTS audio (PCM16, 24 kHz, mono)
        {"type": "ready"}
        {"type": "user_partial", "text": str} / {"type": "user_final", "text": str}
        {"type": "ai_start"} / {"type": "ai_delta", "text": str}
        {"type": "latency", "seconds": float}
        {"type": "ai_audio_done"}        all audio for this reply has been sent
        {"type": "ai_end"}               reply finished, listening again
        {"type": "clear_audio"}          stop playback now (interruption)
        {"type": "error", "message": str}
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI

from .. import realtime
from ..config import BYTES_PER_SECOND, Settings
from ..pipeline import Reply, speak_reply

STATIC_DIR = Path(__file__).parent / "static"
logger = logging.getLogger(__name__)


class WebSession:
    """One browser connection: the same pipeline as the terminal agent, with audio
    coming from and going to the browser instead of local devices."""

    def __init__(self, ws: WebSocket, client: AsyncOpenAI, api_key: str, settings: Settings):
        self.ws = ws
        self.client = client
        self.api_key = api_key
        self.settings = settings
        self.messages = [{"role": "system", "content": settings.system_prompt}]
        self.barge_in = False
        self.speaking = False  # from the start of a reply until the browser finished playing it
        self.turns: asyncio.Queue[str] = asyncio.Queue()
        self.current: asyncio.Task | None = None
        self.playback_done = asyncio.Event()
        self._send_lock = asyncio.Lock()  # several tasks send on the same WebSocket

    async def send_json(self, **message) -> None:
        async with self._send_lock:
            await self.ws.send_text(json.dumps(message))

    async def send_audio(self, pcm: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(pcm)

    async def run(self) -> None:
        try:
            async with realtime.connect_transcription(self.api_key) as oai:
                await oai.send(realtime.session_update_event(self.settings))
                await self.send_json(type="ready")
                async with asyncio.TaskGroup() as tg:
                    tg.create_task(self._from_browser(oai))
                    tg.create_task(self._from_openai(oai))
                    tg.create_task(self._agent_loop())
        except* WebSocketDisconnect:
            pass  # tab closed or conversation ended
        except* Exception as group:
            for exc in group.exceptions:
                logger.exception("session failed", exc_info=exc)
            with contextlib.suppress(Exception):  # the browser may already be gone
                await self.send_json(type="error", message=str(group.exceptions[0]))

    async def _from_browser(self, oai) -> None:
        while True:
            message = await self.ws.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()

            if message.get("bytes") is not None:
                chunk = message["bytes"]
                if self.speaking and not self.barge_in:
                    chunk = bytes(len(chunk))  # mute the mic while the agent speaks
                await oai.send(realtime.audio_append_event(chunk))
                continue

            data = json.loads(message["text"])
            kind = data.get("type")
            if kind == "text":
                text = str(data.get("text", "")).strip()
                if text:
                    if self.speaking:
                        await self._interrupt()
                    self.turns.put_nowait(text)
            elif kind == "config":
                self.barge_in = bool(data.get("barge_in"))
            elif kind == "interrupt":
                await self._interrupt()
            elif kind == "playback_done":
                self.playback_done.set()

    async def _from_openai(self, oai) -> None:
        async for raw in oai:
            event = json.loads(raw)
            kind = event["type"]
            if kind == realtime.SPEECH_STARTED:
                if self.barge_in and self.speaking:
                    await self._interrupt()
            elif kind == realtime.TRANSCRIPT_DELTA:
                await self.send_json(type="user_partial", text=event.get("delta") or "")
            elif kind == realtime.TRANSCRIPT_COMPLETED:
                text = event["transcript"].strip()
                await self.send_json(type="user_final", text=text)
                if text:
                    self.turns.put_nowait(text)
            elif kind == realtime.ERROR:
                await self.send_json(type="error", message=str(event.get("error")))
        raise ConnectionError("The Realtime transcription connection closed.")

    async def _interrupt(self) -> None:
        if self.current and not self.current.done():
            self.current.cancel()
        await self.send_json(type="clear_audio")

    async def _agent_loop(self) -> None:
        while True:
            text = await self.turns.get()
            self.current = asyncio.create_task(self._respond(text))
            await asyncio.wait({self.current})

    async def _respond(self, user_text: str) -> None:
        self.messages.append({"role": "user", "content": user_text})
        self.speaking = True
        self.playback_done.clear()
        started = time.perf_counter()
        reply = Reply()

        async def on_text(delta: str) -> None:
            await self.send_json(type="ai_delta", text=delta)

        async def on_first_audio() -> None:
            await self.send_json(type="latency", seconds=round(time.perf_counter() - started, 2))

        await self.send_json(type="ai_start")
        try:
            await speak_reply(
                self.client,
                self.settings,
                self.messages,
                reply,
                on_text=on_text,
                on_audio=self.send_audio,
                on_first_audio=on_first_audio,
            )
            await self.send_json(type="ai_audio_done")
            # The browser plays in real time; wait for it to report that it finished.
            timeout = reply.audio_bytes / BYTES_PER_SECOND + 5
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.playback_done.wait(), timeout=timeout)
            await asyncio.sleep(self.settings.echo_tail_s)
        except Exception as exc:  # API errors; cancellation (interrupt) passes through
            logger.exception("reply failed")
            await self.send_json(type="clear_audio")
            await self.send_json(type="error", message=repr(exc))
        finally:
            if reply.text:
                self.messages.append({"role": "assistant", "content": reply.text})
            self.speaking = False
            with contextlib.suppress(Exception):  # the browser may have disconnected
                await self.send_json(type="ai_end")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory. Reads `.env` and `VOICE_AGENT_*` settings."""
    load_dotenv()
    app = FastAPI(title="Streaming Voice Agent", docs_url=None, redoc_url=None)
    app.state.settings = settings or Settings.from_env()
    app.state.client = None
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            await ws.send_text(
                json.dumps({"type": "error", "message": "OPENAI_API_KEY is not set on the server."})
            )
            await ws.close()
            return
        if app.state.client is None:
            app.state.client = AsyncOpenAI(api_key=api_key)
        await WebSession(ws, app.state.client, api_key, app.state.settings).run()

    return app


app = create_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="voice-agent-web", description="Run the voice agent web app."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="interface to bind (default: %(default)s)"
    )
    parser.add_argument("--port", type=int, default=8000, help="port (default: %(default)s)")
    args = parser.parse_args(argv)

    print(f"Open http://localhost:{args.port} in Chrome, Edge or Safari")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
