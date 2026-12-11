"""Split a streaming LLM reply into speakable chunks for text-to-speech."""

from __future__ import annotations

import re

# End of a sentence: . ! ? (optionally followed by a closing quote or bracket) and
# whitespace, or a newline. Whitespace is required so "3.5" or "e.g." mid-token
# is not treated as the end of a sentence while the text is still streaming in.
SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*\s+|\n+")


class SentenceChunker:
    """Turn a stream of text deltas into sentence-sized chunks.

    Each complete sentence is released as soon as it arrives, so speech can start
    while the LLM is still writing. Sentences shorter than `min_chars` are merged
    with the next one, because TTS models sound unnatural on fragments like "Sure!".

    >>> c = SentenceChunker(min_chars=10)
    >>> c.feed("Hello there, friend. How ")
    ['Hello there, friend.']
    >>> c.flush()
    'How'
    """

    def __init__(self, min_chars: int = 40) -> None:
        self.min_chars = min_chars
        self._buffer = ""  # text that is not yet a complete sentence
        self._pending = ""  # complete sentences held back until long enough

    def feed(self, delta: str) -> list[str]:
        """Add new text and return any chunks that are ready to speak."""
        self._buffer += delta
        ready: list[str] = []
        while match := SENTENCE_END.search(self._buffer):
            sentence = self._buffer[: match.end()].strip()
            self._buffer = self._buffer[match.end() :]
            self._pending = f"{self._pending} {sentence}".strip()
            if len(self._pending) >= self.min_chars:
                ready.append(self._pending)
                self._pending = ""
        return ready

    def flush(self) -> str | None:
        """Return whatever is left at the end of the stream, if anything."""
        rest = f"{self._pending} {self._buffer}".strip()
        self._pending = self._buffer = ""
        return rest or None
