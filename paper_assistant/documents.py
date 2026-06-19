from dataclasses import dataclass
from pathlib import Path
import hashlib

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document: str
    page: int
    text: str


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_text(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and overlap smaller than size")
    clean = " ".join(text.split())
    if not clean:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + size, len(clean))
        if end < len(clean):
            boundary = clean.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        chunks.append(clean[start:end].strip())
        if end == len(clean):
            break
        start = end - overlap
    return chunks


def extract_pdf(path: Path, chunk_size: int, overlap: int) -> list[Chunk]:
    fingerprint = file_fingerprint(path)[:16]
    chunks: list[Chunk] = []
    reader = PdfReader(path)
    for page_number, page in enumerate(reader.pages, start=1):
        for index, text in enumerate(split_text(page.extract_text() or "", chunk_size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{fingerprint}:{page_number}:{index}",
                    document=path.name,
                    page=page_number,
                    text=text,
                )
            )
    return chunks
