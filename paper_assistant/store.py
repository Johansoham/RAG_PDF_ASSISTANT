from dataclasses import dataclass
from pathlib import Path
import json
import math
import sqlite3

from .documents import Chunk


@dataclass(frozen=True)
class SearchResult:
    document: str
    page: int
    text: str
    score: float


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    denominator = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(x * x for x in right))
    return sum(x * y for x, y in zip(left, right)) / denominator if denominator else 0.0


class VectorStore:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY, document TEXT NOT NULL, page INTEGER NOT NULL,
                text TEXT NOT NULL, embedding TEXT NOT NULL)"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS query_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                retrieval_ms REAL NOT NULL, generation_ms REAL NOT NULL, source_count INTEGER NOT NULL)"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def replace_document(self, document: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("each chunk must have an embedding")
        with self._connect() as connection:
            connection.execute("DELETE FROM chunks WHERE document = ?", (document,))
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                [(c.chunk_id, c.document, c.page, c.text, json.dumps(e)) for c, e in zip(chunks, embeddings)],
            )

    def search(self, query_embedding: list[float], limit: int) -> list[SearchResult]:
        with self._connect() as connection:
            rows = connection.execute("SELECT document, page, text, embedding FROM chunks").fetchall()
        ranked = [
            SearchResult(document=row[0], page=row[1], text=row[2], score=cosine_similarity(query_embedding, json.loads(row[3])))
            for row in rows
        ]
        return sorted(ranked, key=lambda item: item.score, reverse=True)[:limit]

    def stats(self) -> tuple[int, int]:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(DISTINCT document), COUNT(*) FROM chunks").fetchone()
        return int(row[0]), int(row[1])

    def record_query(self, retrieval_ms: float, generation_ms: float, source_count: int) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO query_metrics (retrieval_ms, generation_ms, source_count) VALUES (?, ?, ?)",
                (retrieval_ms, generation_ms, source_count),
            )

    def performance(self) -> tuple[int, float, float]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*), COALESCE(AVG(retrieval_ms), 0), COALESCE(AVG(generation_ms), 0) FROM query_metrics"
            ).fetchone()
        return int(row[0]), float(row[1]), float(row[2])
