# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-11

### Added
- Terminal voice agent (`voice-agent`) using the local microphone and speakers.
- Browser voice agent (`voice-agent-web`) with live transcripts, typed input and a stop button.
- Streaming speech-to-text through the OpenAI Realtime API with server-side voice activity detection.
- Sentence-by-sentence streaming text-to-speech that starts speaking before the LLM reply is finished.
- Jitter buffer, 5 ms fades and short-sentence merging for glitch-free playback.
- Optional voice interruption (barge-in).
