# Hybrid RAG Assistant (BM25 + FAISS) with Gemini and Streamlit

Question answering over the **Invest Telangana Global Summit 2026 Report** (PDF).

| Piece | Implementation |
|---|---|
| **Ingestion** | PDF → **fixed-size chunking** (1000 characters, 200 overlap) → Gemini embeddings → persisted in **FAISS**; chunks also saved as JSON for BM25 |
| **Retrieval** | **Hybrid**: BM25 (keyword) + FAISS (semantic) combined with LangChain `EnsembleRetriever` (weights 0.4 / 0.6) |
| **Generation** | Gemini chat model via LCEL (`prompt \| llm \| parser`), answers only from retrieved context |
| **Frontend** | Streamlit: build index, ask questions, see source pages |
| **Quality** | Input validation, custom exceptions, no hard-coded secrets, offline tests |

> **Why hybrid?** BM25 is strong on exact names and numbers (for example "MoU" or "₹9.7 lakh crore"), while vector search understands meaning when the wording differs. Combining both gives better recall than either alone.

## Architecture

```
 INGESTION                                              QUERY
 PDF ─► PyPDFLoader ─► CharacterTextSplitter            question ─► validate_question
        (fixed 1000 / 200 overlap)                                      │
              │                                                         ▼
              ├─► Gemini embeddings ─► FAISS index        EnsembleRetriever
              └─► chunks.json                              ├─ BM25Retriever   (weight 0.4)
                                                           └─ FAISS retriever (weight 0.6)
                                                                        │ top chunks
                                                                        ▼
                                                  prompt (context in <context> tags) ─► Gemini
                                                                        ▼
                                                              answer + source pages
```

## Project layout

```
hybrid_rag/
├── app.py                 # Streamlit frontend
├── main.py                # CLI: ingest / ask
├── ingest.py              # shortcut: python ingest.py
├── query.py               # shortcut: python query.py "question"
├── requirements.txt
├── requirements-dev.txt   # + pytest
├── pyproject.toml
├── .env.example           # copy to .env
├── rag/
│   ├── config.py          # settings, API key from environment
│   ├── ingestion.py       # load PDF, fixed chunking, build/load index
│   ├── retrieval.py       # hybrid retriever (BM25 + FAISS)
│   ├── rag_chain.py       # validation, prompt, LCEL chain
│   └── exceptions.py      # custom exceptions
├── data/                  # put the PDF here
├── index_store/           # created on first ingest (git-ignored)
├── tests/                 # offline tests (no API key needed)
├── docs/ARCHITECTURE.md
└── examples/sample_questions.md
```

## Setup

**Requirements:** Python 3.10+ and a free Gemini API key.

1. **Get a free API key:** <https://aistudio.google.com/apikey>
2. **Clone and install**
   ```bash
   git clone https://github.com/pravallika202/Hybrid-RAG-Assistant-2026
   cd Hybrid-RAG-Assistant-2026
   python -m pip install -r requirements.txt
   ```
3. **Configure**
   ```bash
   cp .env.example .env               # Windows: copy .env.example .env
   # edit .env  ->  GOOGLE_API_KEY=your-key
   ```
4. **Add the data:** download `Invest Telangana Global Summit 2026 Report.pdf` from
   <https://github.com/list-tuple/Dec2026_Internship> and place it in `data/`.
   If the file name differs, update `pdf_path` in `rag/config.py`.
5. **Build the index** (required once, the index is not stored in git)
   ```bash
   python -m rag.ingestion
   ```
6. **Run**
   ```bash
   streamlit run app.py
   ```
   Open <http://localhost:8501> and ask a question. The sidebar button **Build / Rebuild index** does step 5 from the UI.

## Using it

### Streamlit UI
- Type a question and click **Ask**. The answer is generated only from the report.
- Open **Sources** to see the page number and text of every chunk used.
- Empty, too long (over 500 characters) or invalid input shows a clear message instead of crashing.
- If the report does not contain the answer, the assistant says it could not find it.

### CLI
```bash
python ingest.py
python query.py "What is the total investment announced at the summit?"
python main.py ask "Which sectors had MoUs signed?"
```

## Persistence

Everything is stored in `index_store/`:

| File | Role |
|---|---|
| `index.faiss` | FAISS vector index |
| `index.pkl` | FAISS docstore written by LangChain, created by this app and loaded only from your own disk |
| `chunks.json` | Chunk text and metadata, used to rebuild BM25 at start-up (JSON, not pickle) |

To start fresh, delete `index_store/` and run ingestion again.

## How fixed chunking works (`rag/ingestion.py`)

1. Pages are loaded with `PyPDFLoader`.
2. `CharacterTextSplitter(separator="", chunk_size=1000, chunk_overlap=200)` cuts the text into windows of at most 1000 characters; each window overlaps the previous one by 200 characters so sentences at a boundary are not lost.
3. Every chunk keeps its page number and gets a sequential `chunk_id`.

## Configuration

Secrets come from `.env`:

| Variable | Notes |
|---|---|
| `GOOGLE_API_KEY` | required (`GEMINI_API_KEY` is also accepted) |

Tunable values live in `rag/config.py`:

| Setting | Default |
|---|---|
| `chunk_size` / `chunk_overlap` | `1000` / `200` |
| `top_k` | `4` chunks per retriever |
| `bm25_weight` / `vector_weight` | `0.4` / `0.6` |
| `embedding_model` | `models/gemini-embedding-001` |
| `llm_model` | `gemini-3.5-flash-lite` |
| `max_question_length` | `500` |

**Tuning tips:** raise `bm25_weight` if exact terms matter most, raise `vector_weight` if questions are phrased differently from the report. Changing the chunk settings requires re-running ingestion.

## Security and error handling

- API key is read from the environment only. `.env` is git-ignored, `.env.example` holds a placeholder.
- User input is sanitised (control characters removed) and length-limited.
- The prompt treats retrieved text and the question as data and tells the model to ignore instructions inside them.
- Chunks are stored as JSON. FAISS's own pickle file is loaded only from the local index folder this app created.
- Custom exceptions (`IngestionError`, `RetrievalError`, `InvalidQueryError`) give clear messages in the UI; technical details go to the logs only.

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest
```
The tests cover input validation and fixed chunking and need no API key.

## Troubleshooting

| Problem | Fix |
|---|---|
| `PDF not found` | Put the PDF in `data/` and make sure `pdf_path` in `rag/config.py` matches its name. |
| `GOOGLE_API_KEY is not set` | Create `.env` from `.env.example` and add your key (no quotes or spaces around `=`). |
| `Vector index not found` | Run `python -m rag.ingestion` or click **Build / Rebuild index**. |
| `404 model not found` | Model names change; set `llm_model` / `embedding_model` in `rag/config.py` to a currently available Gemini model. |
| `429 RESOURCE_EXHAUSTED` | Free-tier quota reached. Wait a minute and retry. |
| "Something went wrong" in the UI | Check the terminal running Streamlit for the full error. |

## Extending

- **Reranking:** add a cross-encoder or LLM rerank step after the `EnsembleRetriever`.
- **More documents:** load several PDFs in `load_pdf` and keep the source name in metadata.
- **Other chunking:** swap `CharacterTextSplitter` for `RecursiveCharacterTextSplitter` in `fixed_chunking`.
- **Other vector stores:** replace FAISS with Chroma in `ingestion.py` and `retrieval.py`.

## Author
B.Pravallika (https://github.com/pravallika202/Hybrid-RAG-Assistant-2026)
