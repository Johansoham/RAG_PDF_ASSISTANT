from paper_assistant.documents import Chunk
from paper_assistant.store import VectorStore, cosine_similarity


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_store_replaces_and_searches_document(tmp_path):
    store = VectorStore(tmp_path / "vectors.db")
    chunks = [Chunk("a", "paper.pdf", 1, "alpha"), Chunk("b", "paper.pdf", 2, "beta")]
    store.replace_document("paper.pdf", chunks, [[1.0, 0.0], [0.0, 1.0]])
    results = store.search([1.0, 0.0], 1)
    assert results[0].text == "alpha"
    assert store.stats() == (1, 2)
    store.record_query(10.0, 40.0, 1)
    assert store.performance() == (1, 10.0, 40.0)
