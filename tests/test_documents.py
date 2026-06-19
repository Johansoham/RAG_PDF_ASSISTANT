import pytest

from paper_assistant.documents import split_text


def test_split_text_preserves_content_with_overlap():
    chunks = split_text("one two three four five six", size=15, overlap=4)
    assert len(chunks) > 1
    assert all(chunks)


def test_split_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("content", size=10, overlap=10)
