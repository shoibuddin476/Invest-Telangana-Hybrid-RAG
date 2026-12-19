# Architecture

```
PDF -> PyPDFLoader -> CharacterTextSplitter (fixed 1000 / 200 overlap)
    -> Gemini embeddings -> FAISS index  (+ chunks.json for BM25)

Question -> validate_question
         -> EnsembleRetriever (BM25 0.4 + FAISS 0.6)
         -> prompt (context in <context> tags) -> Gemini -> answer + sources
```

## Modules
| File | Responsibility |
|---|---|
| `rag/config.py` | Settings, API key from environment |
| `rag/ingestion.py` | Load PDF, fixed chunking, build and load index |
| `rag/retrieval.py` | Hybrid retriever (keyword + semantic) |
| `rag/rag_chain.py` | Input validation, prompt, LCEL chain |
| `rag/exceptions.py` | Custom exceptions |
| `app.py` | Streamlit UI |
| `main.py` | Command-line interface |

## Design decisions
- **Fixed chunking** keeps chunk sizes predictable (1000 chars, 200 overlap).
- **Hybrid retrieval**: BM25 catches exact names and numbers, vectors catch meaning.
- **Security**: key from `.env`, validated input, JSON instead of pickle for chunks, context treated as data.
- **Error handling**: custom exceptions, friendly UI messages, details only in logs.