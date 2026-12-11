from streaming_voice_agent.chunking import SentenceChunker


def stream(text: str, min_chars: int = 40) -> list[str]:
    """Feed `text` one character at a time, like an LLM token stream."""
    chunker = SentenceChunker(min_chars)
    chunks = [c for ch in text for c in chunker.feed(ch)]
    if rest := chunker.flush():
        chunks.append(rest)
    return chunks


def test_short_sentences_are_merged_until_long_enough():
    text = "Sure! I'd love to help with that today. Ok. Bye"
    assert stream(text) == ["Sure! I'd love to help with that today. Ok.", "Bye"]


def test_long_sentence_is_released_as_soon_as_it_ends():
    chunker = SentenceChunker(min_chars=10)
    assert chunker.feed("This sentence is long enough.") == []  # no trailing space yet
    assert chunker.feed(" Next") == ["This sentence is long enough."]
    assert chunker.flush() == "Next"


def test_decimal_points_do_not_split_sentences():
    assert stream("The price is 3.5 dollars per unit today.", min_chars=5) == [
        "The price is 3.5 dollars per unit today."
    ]


def test_newlines_and_closing_quotes_end_sentences():
    assert stream('He said "hello there friend!" then left\nNew line here', min_chars=5) == [
        'He said "hello there friend!"',
        "then left",
        "New line here",
    ]


def test_flush_on_empty_stream_returns_none():
    assert SentenceChunker().flush() is None
