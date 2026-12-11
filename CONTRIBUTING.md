# Contributing

Thanks for your interest in improving Streaming Voice Agent! Bug reports, ideas and pull requests are welcome.

## Development setup

```bash
git clone https://github.com/Yogesh2072/streaming-voice-agent.git
cd streaming-voice-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add your OPENAI_API_KEY
```

## Before you open a pull request

```bash
ruff check .          # lint
ruff format .         # format
pytest                # tests (no API key or audio device needed)
```

- Keep pull requests focused on one change and describe the behaviour before and after.
- Add or update tests for logic changes. The tests use fake OpenAI clients, so they run offline.
- Audio callbacks run on real-time threads: never block, log or make network calls inside them.

## Reporting bugs

Please include your OS, Python version, browser (for the web app), the steps to reproduce,
and any output from the terminal or the browser console.
