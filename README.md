# Streaming Voice Agent

[![CI](https://github.com/Yogesh2072/streaming-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Yogesh2072/streaming-voice-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A low-latency voice assistant you can talk to naturally, in your **terminal** or your **browser**.
Speech-to-text, the LLM reply and text-to-speech all **stream concurrently**, so the assistant
starts speaking after its first sentence instead of waiting for the whole reply.

In local testing, the first audio arrived **1.7–3 s** after the end of the user's turn, depending on network and API load.

## Features

- **Streaming speech-to-text.** Mic audio is sent in 100 ms chunks over a WebSocket to the OpenAI Realtime API. Server-side voice activity detection decides when you've finished, and your words appear live as you speak.
- **Sentence-by-sentence text-to-speech.** The LLM reply is streamed, cut into sentences, and each sentence is synthesised while the next one is still being written.
- **Glitch-free playback.** A 250 ms jitter buffer, 5 ms fades between sentences and short-sentence merging remove clicks and choppy audio.
- **Voice interruption (barge-in).** With headphones, start talking and the assistant stops mid-sentence.
- **Two front ends, one pipeline.**
  - **Terminal app:** uses your local microphone and speakers.
  - **Web app:** FastAPI + WebSockets on the server, AudioWorklets in the browser. Your API key stays on the server.
- **Tested offline.** The unit tests use fake OpenAI clients and need no API key or audio device.

## Architecture

```mermaid
flowchart LR
    Mic["Microphone<br/>(PCM16, 24 kHz)"] -- "100 ms chunks<br/>WebSocket" --> STT["OpenAI Realtime<br/>transcription + VAD"]
    STT -- "final transcript" --> LLM["Chat completion<br/>stream=True"]
    LLM -- "tokens" --> Chunker["SentenceChunker"]
    Chunker -- "sentences<br/>(asyncio.Queue)" --> TTS["OpenAI TTS<br/>PCM stream"]
    TTS -- "faded audio chunks" --> Buffer["JitterBuffer"]
    Buffer --> Speaker["Speaker"]
    STT -. "speech started<br/>(barge-in)" .-> Buffer
```

The LLM step (the producer) and the TTS step (the consumer) run as two asyncio tasks connected by a queue. That's why speech starts before the reply is complete. The full walkthrough, including how the audio threads and asyncio cooperate, is in [docs/how-it-works.md](docs/how-it-works.md).

## Quick start

**Requirements:** Python 3.11+, an [OpenAI API key](https://platform.openai.com/api-keys), and a microphone. On Linux, also install PortAudio (`sudo apt install libportaudio2`).

```bash
git clone https://github.com/Yogesh2072/streaming-voice-agent.git
cd streaming-voice-agent
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env        # then put your OPENAI_API_KEY in .env
```

### Terminal

```bash
voice-agent                 # speak any time; Ctrl+C to quit
voice-agent --barge-in      # with headphones: interrupt the assistant by talking
voice-agent --voice alloy   # pick a different TTS voice
```

### Browser

```bash
voice-agent-web             # then open http://localhost:8000
```

Click **Start conversation**, allow microphone access, and talk. You can also type messages, stop the reply with **Stop speaking**, or turn on **Interrupt by voice** when you're wearing headphones.

Supported browsers: Chrome, Edge and Safari. Browsers only allow microphone access on `localhost` or over HTTPS.

## Configuration

Settings are read from environment variables or `.env`. See [.env.example](.env.example).

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | (required) | Your OpenAI API key |
| `VOICE_AGENT_LLM_MODEL` | `gpt-4.1-mini` | Chat model for replies |
| `VOICE_AGENT_STT_MODEL` | `gpt-4o-transcribe` | Realtime transcription model |
| `VOICE_AGENT_STT_LANGUAGE` | `en` | Language of the user's speech |
| `VOICE_AGENT_TTS_MODEL` | `gpt-4o-mini-tts` | Text-to-speech model |
| `VOICE_AGENT_TTS_VOICE` | `coral` | TTS voice |
| `VOICE_AGENT_TTS_INSTRUCTIONS` | warm, cheerful tone | Speaking style for TTS |
| `VOICE_AGENT_VAD_SILENCE_MS` | `600` | Silence that ends your turn |
| `VOICE_AGENT_MIN_TTS_CHARS` | `40` | Shorter sentences are merged before TTS |
| `VOICE_AGENT_PREBUFFER_MS` | `250` | Audio buffered before playback starts |
| `VOICE_AGENT_BARGE_IN` | `0` | `1` enables voice interruption in the terminal app |

## How latency is kept low

| Technique | Where | Effect |
| --- | --- | --- |
| Streaming STT with server-side VAD | `realtime.py` | Transcription runs while you talk; no upload after you stop |
| Streaming LLM + sentence chunking | `pipeline.py`, `chunking.py` | TTS starts on the first sentence, not the full reply |
| Concurrent producer/consumer tasks | `pipeline.py` | Sentence N+1 is synthesised while sentence N plays |
| Raw PCM output | `pipeline.py` | No decoding step before playback |
| Jitter buffer + fades | `audio_buffer.py`, `dsp.py` | Smooth audio without waiting for whole clips |

## Project structure

```
src/streaming_voice_agent/
├── config.py         # Settings (env-driven) and audio constants
├── realtime.py       # OpenAI Realtime transcription: connection and events
├── chunking.py       # SentenceChunker: LLM token stream -> speakable chunks
├── pipeline.py       # speak_reply(): streaming LLM -> streaming TTS
├── dsp.py            # fade() for click-free joins
├── audio_buffer.py   # thread-safe JitterBuffer for real-time playback
├── cli.py            # terminal app (sounddevice mic + speaker)
└── web/
    ├── server.py     # FastAPI app: WebSocket relay between browser and OpenAI
    └── static/       # browser UI and AudioWorklets (mic capture, playback)
tests/                # offline tests with fake OpenAI clients
```

## Development

```bash
pip install -e ".[dev]"
pytest            # run the tests
ruff check .      # lint
ruff format .     # format
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Troubleshooting

- **The assistant transcribes its own voice.** You're on speakers with barge-in enabled. Use headphones, or leave barge-in off, which mutes the mic while the assistant speaks.
- **Choppy or "burpy" audio.** The terminal app prints an `audio glitches` line when the buffer ran dry or the sound card missed a deadline. Try `VOICE_AGENT_PREBUFFER_MS=400`.
- **No microphone in the browser.** Open the page on `localhost`, not a LAN IP, and check the browser's site permissions.
- **macOS asks for microphone access.** Allow it for your terminal app or IDE, then restart it.

## Roadmap

- [ ] Tool calling (e.g. weather, calendar) during voice conversations
- [ ] Pluggable STT/TTS providers
- [ ] Firefox support (resample audio inside the AudioWorklets)
- [ ] Docker image for the web app

## License

[MIT](LICENSE) © 2026 Yogesh Sharma
