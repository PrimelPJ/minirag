"""Tests for MiniRAG — run with: python -m pytest tests/"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from retriever import SentenceChunker, TFIDFEmbedder, FlatVectorStore, Chunk
from pipeline import RAGPipeline, RAGConfig


# ── Chunker ────────────────────────────────────────────────────────────────

def test_chunker_basic():
    text = "A. B. C. D. E. F. G."
    chunks = SentenceChunker(chunk_size=3, overlap=1).chunk(text, "test")
    assert len(chunks) >= 2
    assert all(c.doc_id == "test" for c in chunks)

def test_chunker_overlap():
    text = "One. Two. Three. Four. Five. Six."
    chunks = SentenceChunker(chunk_size=3, overlap=1).chunk(text, "d")
    # Windows: [0,1,2], [2,3,4], [4,5] — last two sentences of first window appear in second
    assert chunks[0].text.split(". ")[-1] in chunks[1].text


# ── Embedder ───────────────────────────────────────────────────────────────

def test_embedder_fit_transform():
    texts = ["the cat sat on the mat", "dogs run in the park"]
    emb = TFIDFEmbedder().fit(texts)
    v = emb.embed("cat mat")
    assert len(v) == len(emb._vocab)
    # L2 norm ≈ 1
    import math
    norm = math.sqrt(sum(x*x for x in v))
    assert abs(norm - 1.0) < 1e-6

def test_embedder_similar_closer():
    texts = ["python programming language", "java programming language", "football soccer sport"]
    emb = TFIDFEmbedder().fit(texts)
    v_python = emb.embed("python code")
    v_java   = emb.embed("java code")
    v_sport  = emb.embed("sport game")
    from retriever import FlatVectorStore
    # python and java should be closer to each other than to sport
    import math
    def cos(a, b):
        return sum(x*y for x,y in zip(a,b))
    assert cos(v_python, v_java) > cos(v_python, v_sport)


# ── Vector Store ───────────────────────────────────────────────────────────

def test_store_search_returns_top_k():
    emb = TFIDFEmbedder()
    texts = [f"document about topic {i}" for i in range(10)]
    emb.fit(texts)
    chunks = [Chunk(t, "d", i, emb.embed(t)) for i, t in enumerate(texts)]
    store = FlatVectorStore()
    store.add(chunks)
    results = store.search(emb.embed("topic 3"), top_k=3)
    assert len(results) == 3
    assert results[0].score >= results[1].score >= results[2].score


# ── Pipeline ───────────────────────────────────────────────────────────────

DOCS = {
    "doc_a": "The sky is blue. Clouds are white. The sun rises in the east.",
    "doc_b": "Python is a programming language. It is easy to learn. Many use it for data science.",
}

def test_pipeline_ingest_and_query():
    pipe = RAGPipeline(RAGConfig(top_k=2))
    pipe.ingest(DOCS)
    response = pipe.query("What colour is the sky?")
    assert response.answer
    assert len(response.sources) == 2

def test_pipeline_sources_are_relevant():
    pipe = RAGPipeline(RAGConfig(top_k=3))
    pipe.ingest(DOCS)
    response = pipe.query("programming language")
    source_ids = [r.chunk.doc_id for r in response.sources]
    assert "doc_b" in source_ids
