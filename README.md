# MiniRAG

**A zero-dependency Retrieval-Augmented Generation pipeline in ~300 lines of pure Python.**

> Ingest documents → chunk → embed → index → retrieve → generate grounded answers.

---

## Architecture

Open `diagram.html` in a browser for the full interactive architecture reference.

```
Documents
   │
   ▼
SentenceChunker        ← overlapping sentence windows
   │  List[Chunk]
   ▼
TFIDFEmbedder.fit()    ← builds vocab + IDF weights from corpus
   │  chunk.embedding = float[vocab_size]
   ▼
FlatVectorStore        ← in-memory cosine index

                            ┌─── Query ───┐
                            │  question   │
                            ▼             │
                     TFIDFEmbedder        │
                     .embed(question)     │
                            │ q_vec       │
                            ▼             │
                     FlatVectorStore      │
                     .search(q_vec, k)    │
                            │ top-k chunks│
                            ▼             │
                     [Reranker]  optional │
                            │             │
                            ▼             │
                       Generator ◄────────┘
                            │
                            ▼
                       RAGResponse
```

## Quick Start

```python
from src.pipeline import RAGPipeline, RAGConfig

pipe = RAGPipeline(RAGConfig(chunk_size=5, overlap=1, top_k=4))

pipe.ingest({
    "wiki_rag": "Retrieval-Augmented Generation combines ...",
    "internal_docs": "Our Q3 report shows ...",
})

response = pipe.query("What is RAG?")
print(response.answer)
print(response.sources)     # List[RetrievalResult] with doc_id + score
```

## Swap-outs

| Component | Default | Prod replacement |
|-----------|---------|-----------------|
| Embedder | TF-IDF sparse | `text-embedding-3-small`, BGE, E5 |
| Vector Store | Flat brute-force | FAISS HNSW, pgvector, Pinecone |
| Reranker | None | Cohere Rerank v3, ms-marco MiniLM |
| Generator | Extractive stub | Any LLM via API |

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

## File Structure

```
minirag/
├── src/
│   ├── retriever.py    # Chunker, Embedder, VectorStore
│   └── pipeline.py     # RAGPipeline orchestrator + demo
├── tests/
│   └── test_minirag.py
├── diagram.html        # Interactive architecture diagram
└── README.md
```

## Design Decisions

- **Sentence overlap** prevents answers from being cut at chunk boundaries
- **L2 normalisation** of embeddings makes cosine = dot product (faster in prod)
- **Fit on corpus** ensures IDF weights reflect actual document frequencies
- **RAGConfig dataclass** makes every hyperparameter explicit and testable
- **Generator is a stub** — the retrieval logic is framework-agnostic

## License

MIT
