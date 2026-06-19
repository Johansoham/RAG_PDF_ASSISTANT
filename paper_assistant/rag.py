from dataclasses import dataclass
from pathlib import Path
import time

from .config import Settings
from .documents import extract_pdf
from .ollama import OllamaClient
from .store import SearchResult, VectorStore


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[SearchResult]
    retrieval_ms: float
    generation_ms: float


class PaperAssistant:
    def __init__(self, settings: Settings):
        settings.ensure_directories()
        self.settings = settings
        self.store = VectorStore(settings.database_path)
        self.models = OllamaClient(settings.ollama_url, settings.chat_model, settings.embedding_model)

    def ingest(self, paths: list[Path]) -> tuple[int, int]:
        document_count = chunk_count = 0
        for path in paths:
            chunks = extract_pdf(path, self.settings.chunk_size, self.settings.chunk_overlap)
            if not chunks:
                continue
            embeddings = self.models.embed([chunk.text for chunk in chunks])
            self.store.replace_document(path.name, chunks, embeddings)
            document_count += 1
            chunk_count += len(chunks)
        return document_count, chunk_count

    def ask(self, question: str) -> Answer:
        retrieval_start = time.perf_counter()
        query_vector = self.models.embed([question])[0]
        sources = self.store.search(query_vector, self.settings.top_k)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000
        if not sources:
            return Answer("No indexed documents were found. Add and index PDFs first.", [], retrieval_ms, 0.0)

        context = "\n\n".join(
            f"[Source {index}: {item.document}, page {item.page}]\n{item.text}"
            for index, item in enumerate(sources, start=1)
        )
        prompt = f"""You are a careful academic document assistant. Answer only from the supplied context.
If the context is insufficient, say so. Cite claims inline as [Source N]. Do not invent citations.

Context:
{context}

Question: {question}
Answer:"""
        generation_start = time.perf_counter()
        text = self.models.generate(prompt)
        generation_ms = (time.perf_counter() - generation_start) * 1000
        self.store.record_query(retrieval_ms, generation_ms, len(sources))
        return Answer(text, sources, retrieval_ms, generation_ms)
