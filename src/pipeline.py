"""
MiniRAG — Pipeline
End-to-end orchestration: ingest → retrieve → augment → generate.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

from retriever import (
    Chunk, RetrievalResult,
    SentenceChunker, TFIDFEmbedder, FlatVectorStore,
)


# ---------------------------------------------------------------------------
# Generator  (stub — plug in any LLM call here)
# ---------------------------------------------------------------------------

class Generator:
    """
    Wraps an LLM completion call.
    Default implementation is a simple extractive placeholder.
    """

    def generate(self, query: str, context_chunks: list[Chunk]) -> str:
        context = "\n\n---\n\n".join(c.text for c in context_chunks)
        # ── Real usage: replace below with openai.chat.completions.create(...)
        prompt = (
            f"Answer the question using ONLY the context below.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        # Stub: return the most relevant sentence from top chunk
        if context_chunks:
            first_sentences = context_chunks[0].text.split(". ")
            return first_sentences[0] + "." if first_sentences else context_chunks[0].text
        return "I don't have enough context to answer that."


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------

@dataclass
class RAGConfig:
    chunk_size: int = 5          # sentences per chunk
    overlap: int = 1             # sentence overlap between chunks
    top_k: int = 4               # chunks retrieved per query
    rerank: bool = False         # placeholder for cross-encoder reranking


class RAGPipeline:
    """
    MiniRAG — full pipeline.

    Usage
    -----
    pipe = RAGPipeline()
    pipe.ingest({"doc1": "Long text...", "doc2": "Another doc..."})
    answer = pipe.query("What is X?")
    """

    def __init__(self, config: Optional[RAGConfig] = None, generator: Optional[Generator] = None):
        self.config = config or RAGConfig()
        self._chunker = SentenceChunker(self.config.chunk_size, self.config.overlap)
        self._embedder = TFIDFEmbedder()
        self._store = FlatVectorStore()
        self._generator = generator or Generator()
        self._ingested = False

    # -- Ingestion ----------------------------------------------------------

    def ingest(self, documents: dict[str, str]) -> "RAGPipeline":
        """
        documents: {doc_id: full_text}
        Chunks → embeds (fit+transform) → indexes.
        """
        all_chunks: list[Chunk] = []
        for doc_id, text in documents.items():
            all_chunks.extend(self._chunker.chunk(text, doc_id))

        # Fit TF-IDF on corpus then embed each chunk
        self._embedder.fit([c.text for c in all_chunks])
        for chunk in all_chunks:
            chunk.embedding = self._embedder.embed(chunk.text)

        self._store.add(all_chunks)
        self._ingested = True
        print(f"[RAG] Indexed {len(all_chunks)} chunks from {len(documents)} documents.")
        return self

    # -- Query --------------------------------------------------------------

    def query(self, question: str) -> "RAGResponse":
        assert self._ingested, "Call ingest() before query()"

        q_vec = self._embedder.embed(question)
        results: list[RetrievalResult] = self._store.search(q_vec, self.config.top_k)

        # Optional rerank placeholder
        if self.config.rerank:
            results = self._rerank(question, results)

        context_chunks = [r.chunk for r in results]
        answer = self._generator.generate(question, context_chunks)

        return RAGResponse(
            question=question,
            answer=answer,
            sources=results,
        )

    # -- Rerank (stub) -------------------------------------------------------

    def _rerank(self, query: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        """Cross-encoder reranking placeholder. Swap in a model here."""
        return results  # noop until wired up

    # -- Stats ---------------------------------------------------------------

    @property
    def index_size(self) -> int:
        return self._store.size


@dataclass
class RAGResponse:
    question: str
    answer: str
    sources: list[RetrievalResult]

    def __str__(self) -> str:
        src_ids = ", ".join(r.chunk.doc_id for r in self.sources[:3])
        return (
            f"Q: {self.question}\n"
            f"A: {self.answer}\n"
            f"Sources: [{src_ids}] (top {len(self.sources)} chunks, "
            f"scores: {[round(r.score,3) for r in self.sources]})"
        )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    docs = {
        "ai_basics": (
            "Machine learning is a subset of artificial intelligence. "
            "It enables systems to learn from data without being explicitly programmed. "
            "Deep learning uses neural networks with many layers. "
            "Transformers revolutionised NLP by introducing self-attention. "
            "BERT and GPT are both based on the transformer architecture. "
            "Pre-training on large corpora followed by fine-tuning became the dominant paradigm."
        ),
        "rag_paper": (
            "Retrieval-Augmented Generation combines parametric and non-parametric memory. "
            "The retriever fetches relevant documents from an external knowledge base. "
            "The generator conditions on both the query and retrieved context. "
            "RAG reduces hallucination by grounding responses in retrieved evidence. "
            "Facebook AI introduced RAG in 2020 as a general framework. "
            "Hybrid retrieval blends dense and sparse signals for better recall."
        ),
    }

    pipe = RAGPipeline(RAGConfig(top_k=3))
    pipe.ingest(docs)

    response = pipe.query("What is retrieval-augmented generation?")
    print(response)
