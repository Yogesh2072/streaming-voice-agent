# How it works

This guide walks through one conversational turn, from the moment you speak to the moment you hear
the reply. It also explains how audio threads and asyncio work together, which is the trickiest part
of a real-time voice app.

## The problem with the simple approach

A naive voice assistant runs its stages one after another:

```
record until silence -> upload the clip -> wait for the full LLM reply -> synthesise it all -> play
```

Each stage waits for the previous one to finish completely, so the user sits in silence for several
seconds. This project overlaps the stages instead: each stage starts working on partial output from the
previous one.

## One turn, step by step

| Step | Where it runs | What happens |
| --- | --- | --- |
| 1 | mic thread | `_on_mic()` receives 100 ms of audio and hands it to the event loop |
| 2 | asyncio task | `_send_mic()` sends it to OpenAI as an `input_audio_buffer.append` event |
| 3 | asyncio task | `_receive_transcripts()` prints partial transcripts as they arrive |
| 4 | OpenAI (server VAD) | ~600 ms of silence ends your turn; a final transcript is sent |
| 5 | asyncio task | `_agent_loop()` takes the transcript and starts a reply task |
| 6 | asyncio task | `speak_reply()` producer streams the LLM reply and cuts it into sentences |
| 7 | asyncio task | `speak_reply()` consumer synthesises each sentence and writes the audio to the buffer |
| 8 | speaker thread | `StreamingPlayer._callback()` reads from the jitter buffer and plays it |

Steps 6, 7 and 8 overlap: while sentence 1 is playing, sentence 2 is being synthesised and sentence 3
is still being written by the LLM.

## Threads vs asyncio

The app uses two kinds of concurrency.

**Audio threads (owned by `sounddevice`).** The sound card needs data on a strict schedule, so
`sounddevice` calls our callbacks on its own high-priority threads every few milliseconds:

- `_on_mic()` receives recorded audio.
- `StreamingPlayer._callback()` is asked for the next block of audio to play.

These callbacks must be fast and must never block: no `await`, no network calls, no slow logging.
If one is late, you hear a crackle.

**asyncio (the main thread).** Everything that waits on the network runs as asyncio tasks on one
thread: the Realtime WebSocket, the LLM stream and the TTS stream. When a task `await`s network data,
it pauses and another task runs. Nothing runs in parallel, but nothing sits idle either.

### How the two sides exchange data safely

When two threads touch the same data at the same time, you get race conditions. The app avoids them
with a few thread-safe tools:

| Tool | Used for |
| --- | --- |
| `loop.call_soon_threadsafe(...)` | The mic thread asks the event loop to queue a chunk. asyncio objects are not thread-safe, so the mic thread never touches the queue directly. |
| `threading.Lock` (inside `JitterBuffer`) | Only one thread at a time may change the playback buffer: the event loop writing, or the speaker thread reading. |
| `threading.Event` (`speaking`) | A thread-safe true/false flag the mic thread checks to decide whether to mute itself. |
| `asyncio.Queue` | Passes transcripts and sentences between asyncio tasks (same thread). |

## Smooth playback

Network audio arrives in bursts, but the sound card consumes it at a fixed rate. Three techniques keep
playback clean:

1. **Jitter buffer.** Playback starts only once 250 ms of audio is queued, and after running dry it
   waits until 250 ms is queued again. A brief network stall then causes one clean pause instead of
   a word chopped in half.
2. **Fades.** Each sentence is synthesised separately, so its first and last 5 ms are faded to avoid
   clicks where two clips meet.
3. **Sentence merging.** TTS sounds unnatural on fragments like "Sure!", so sentences shorter than
   40 characters are merged with the next one.

## Interruptions (barge-in)

With barge-in enabled, the Realtime API sends `input_audio_buffer.speech_started` as soon as you start
talking. The agent then cancels the reply task (which stops the LLM and TTS streams) and clears the
jitter buffer, so the speaker goes silent within milliseconds. The partial reply stays in the
conversation history so the model knows what it had already said.

On speakers, the microphone would pick up the assistant's own voice, so by default the mic is replaced
with silence while the assistant is speaking.

## The web version

The browser takes over the audio threads. AudioWorklets run on the browser's audio thread:

- `MicProcessor` converts microphone samples to 16-bit PCM and posts 100 ms chunks to the page.
- `PlayerProcessor` is a JavaScript port of `JitterBuffer`.

The FastAPI server relays between the browser and OpenAI over a single WebSocket per tab, using the
same `speak_reply()` pipeline as the terminal app. The message protocol is documented at the top of
[`web/server.py`](../src/streaming_voice_agent/web/server.py).
