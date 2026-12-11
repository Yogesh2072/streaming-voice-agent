import json

from fastapi.testclient import TestClient

from streaming_voice_agent.config import Settings
from streaming_voice_agent.realtime import session_update_event
from streaming_voice_agent.web.server import create_app


def test_index_static_files_and_health():
    client = TestClient(create_app(Settings()))
    page = client.get("/")
    assert page.status_code == 200
    assert "Voice Agent" in page.text
    for path in ("/static/app.js", "/static/worklets.js", "/static/style.css"):
        assert client.get(path).status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}


def test_websocket_reports_missing_api_key(monkeypatch):
    app = create_app(Settings())
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(app).websocket_connect("/ws") as ws:
        message = ws.receive_json()
    assert message["type"] == "error"
    assert "OPENAI_API_KEY" in message["message"]


def test_realtime_session_uses_settings():
    settings = Settings(stt_model="test-model", stt_language="hi", vad_silence_ms=900)
    session = json.loads(session_update_event(settings))["session"]
    audio_in = session["audio"]["input"]
    assert session["type"] == "transcription"
    assert audio_in["format"] == {"type": "audio/pcm", "rate": 24000}
    assert audio_in["transcription"] == {"model": "test-model", "language": "hi"}
    assert audio_in["turn_detection"]["silence_duration_ms"] == 900


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("VOICE_AGENT_TTS_VOICE", "alloy")
    monkeypatch.setenv("VOICE_AGENT_PREBUFFER_MS", "100")
    settings = Settings.from_env()
    assert settings.tts_voice == "alloy"
    assert settings.prebuffer_ms == 100
    assert settings.prebuffer_bytes == 4800
