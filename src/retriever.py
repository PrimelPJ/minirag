"""
MiniRAG — Retriever
Handles chunking, embedding, and vector search over a document corpus.
"""

from __future__ import annotations
import math
import re
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data primitives
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A single text chunk with its source metadata."""
    text: str
    doc_id: str
    chunk_index: int
    embedding: Optional[list[float]] = field(default=None, repr=False)

    @property
    def id(self) -> str:
        return f"{self.doc_id}#{self.chunk_index}"


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------

class SentenceChunker:
    """
    Splits documents into overlapping sentence windows.
    Window = chunk_size sentences, stride = chunk_size - overlap sentences.
    """

    def __init__(self, chunk_size: int = 5, overlap: int = 1):
        assert overlap < chunk_size, "overlap must be less than chunk_size"
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _split_sentences(self, text: str) -> list[str]:
        # Naive sentence splitter — swap for spaCy in prod
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        sentences = self._split_sentences(text)
        stride = self.chunk_size - self.overlap
        chunks: list[Chunk] = []
        i = 0
        idx = 0
        while i < len(sentences):
            window = sentences[i : i + self.chunk_size]
            chunks.append(Chunk(
                text=" ".join(window),
                doc_id=doc_id,
                chunk_index=idx,
            ))
            i += stride
            idx += 1
        return chunks


# ---------------------------------------------------------------------------
# Embedder  (TF-IDF stub — plug in OpenAI / sentence-transformers here)
# ---------------------------------------------------------------------------

class TFIDFEmbedder:
    """
    Lightweight TF-IDF embedder for zero-dependency usage.
    Replace `.embed()` with an API call to get dense vectors.
    """

    def __init__(self):
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}
        self._fitted = False

    # -- Fit ----------------------------------------------------------------

    def fit(self, texts: list[str]) -> "TFIDFEmbedder":
        N = len(texts)
        df: dict[str, int] = {}
        for text in texts:
            for tok in self._tokenize(text):
                if tok not in self._vocab:
                    self._vocab[tok] = len(self._vocab)
                df[tok] = df.get(tok, 0) + 1
        self._idf = {
            tok: math.log((N + 1) / (count + 1)) + 1
            for tok, count in df.items()
        }
        self._fitted = True
        return self

    # -- Transform ----------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        assert self._fitted, "Call fit() before embed()"
        counts: dict[str, int] = {}
        tokens = self._tokenize(text)
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
        vec = [0.0] * len(self._vocab)
        for tok, cnt in counts.items():
            if tok in self._vocab:
                tf = cnt / max(len(tokens), 1)
                vec[self._vocab[tok]] = tf * self._idf.get(tok, 1.0)
        # L2 normalise
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    # -- Helpers ------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------------------------
# Vector Store  (in-memory flat index — swap for FAISS / pgvector in prod)
# ---------------------------------------------------------------------------

class FlatVectorStore:
    """
    Brute-force cosine-similarity search.
    O(n·d) per query — fine for <100 k chunks.
    """

    def __init__(self):
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            assert chunk.embedding is not None, f"Chunk {chunk.id} has no embedding"
        self._chunks.extend(chunks)

    def search(self, query_vec: list[float], top_k: int = 5) -> list[RetrievalResult]:
        if not self._chunks:
            return []
        scored = [
            RetrievalResult(c, self._cosine(query_vec, c.embedding))  # type: ignore[arg-type]
            for c in self._chunks
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    @property
    def size(self) -> int:
        return len(self._chunks)
