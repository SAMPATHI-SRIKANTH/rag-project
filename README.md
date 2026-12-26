# DocQuery AI — Production-Grade Document Analyzer (RAG Pipeline)

A full-stack **Retrieval-Augmented Generation (RAG)** application engineered with **FastAPI**, **LangChain**, **ChromaDB**, **React.js**, and a **dual-provider LLM Factory (Google Gemini & OpenAI)**. Designed for strict document grounding, real-time token streaming via Server-Sent Events (SSE), source-level page citations, and zero-hallucination threshold gating.

---

## 1. System Architecture

```mermaid
flowchart LR
    UI["React.js Frontend (Drag & Drop + SSE Chat)"]
    API["FastAPI Backend + Request-ID Middleware"]
    PDF["PDF Processor (Magic-Byte Check + PyPDF + Splitter)"]
    REG["Document Registry (SHA-256 Dedup + Metadata)"]
    VDB[("ChromaDB (Cosine HNSW Vector Store)")]
    LLM["LLM Factory (Gemini / OpenAI)"]

    UI -->|"POST /api/v1/documents/upload"| API
    API --> PDF -->|"Chunks + Page Metadata"| VDB
    API --> REG

    UI -->|"POST /api/v1/chat/stream (SSE)"| API
    API -->|"1. Query Reformulation"| LLM
    API -->|"2. Top-K Cosine Search"| VDB
    VDB -->|"3. Score >= Threshold Gate"| API
    API -->|"4. Grounded XML Context Prompt"| LLM
    LLM -->|"5. Streamed Tokens + Page Citations"| UI
```

---

## 2. Production Engineering Highlights (Resume & Interview Talking Points)

1. **Dual-Provider Factory Pattern (`backend/app/services/llm_factory.py`)**
   - Cleanly abstracts `ChatGoogleGenerativeAI` / `GoogleGenerativeAIEmbeddings` and `ChatOpenAI` / `OpenAIEmbeddings` behind LangChain's `BaseChatModel` and `Embeddings` interfaces.
   - Allows switching LLM providers per-request without touching retrieval or prompt orchestration logic.
2. **Hallucination Prevention & Prompt Injection Defense (`backend/app/services/rag_engine.py`)**
   - **Relevance Threshold Gating:** ChromaDB is configured with `hnsw:space = cosine` so similarity scores stay normalized in `[0, 1]`. If no retrieved chunk clears `RELEVANCE_SCORE_THRESHOLD`, the pipeline short-circuits *before* invoking the generation LLM and returns a safe refusal (`grounded: false`).
   - **XML Context Sandboxing:** Retrieved excerpts are wrapped in `<context_chunk index="..." filename="..." page="...">` tags and paired with strict system instructions treating retrieved text as untrusted passive data.
   - **Multi-Turn Query Contextualization:** Follow-up questions are rewritten using conversation history into standalone search queries before vector retrieval.
3. **Resilient PDF Ingestion Pipeline (`backend/app/services/pdf_processor.py`)**
   - Validates extension, size cap (`MAX_FILE_SIZE_MB`), and `%PDF-` magic header bytes.
   - Computes **SHA-256 content hashes** (`DocumentRegistry`) to prevent duplicate embedding costs on re-uploads.
   - Detects scanned/image-only PDFs with zero extractable text and returns an actionable `422 Unprocessable Entity` error.
4. **Real-Time SSE Streaming (`POST /api/v1/chat/stream`)**
   - Streams `event: metadata` (citations, grounding flag, active model) followed by `event: token` deltas and `event: done`, giving immediate visual feedback in the React chat UI.
5. **Observability & Automated Testing**
   - JSON structured logging with `X-Request-ID` correlation headers and per-request latency (`backend/app/core/logging.py`).
   - Deterministic `pytest` suite (`backend/tests/`) using mocked embeddings and chat models so CI runs offline in seconds.

---

## 3. Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── dependencies.py
│   │   │   └── routes/
│   │   │       ├── chat.py          # JSON & SSE streaming chat endpoints
│   │   │       ├── documents.py     # Upload, list, delete PDFs
│   │   │       └── health.py        # Health & vector index stats
│   │   ├── core/
│   │   │   ├── config.py            # Typed Pydantic Settings
│   │   │   └── logging.py           # JSON logs + X-Request-ID middleware
│   │   ├── schemas/
│   │   │   └── models.py            # Request/response contracts
│   │   ├── services/
│   │   │   ├── document_registry.py # Thread-safe JSON metadata & SHA-256 dedup
│   │   │   ├── llm_factory.py       # Gemini / OpenAI Factory Pattern
│   │   │   ├── pdf_processor.py     # Validation, extraction & chunking
│   │   │   ├── rag_engine.py        # Query condensation, threshold gate, LCEL
│   │   │   └── vector_store.py      # Persistent ChromaDB cosine store
│   │   └── main.py
│   ├── tests/
│   │   ├── conftest.py
│   │   ├── test_api_rag.py
│   │   └── test_pdf_processor.py
│   ├── .env.example
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js            # Fetch + SSE stream parser
│   │   ├── components/
│   │   │   ├── ChatPanel.jsx        # Real-time streaming chat & grounding badge
│   │   │   ├── DocumentSidebar.jsx  # Drag-and-drop upload & doc scope filter
│   │   │   └── SourceCitations.jsx  # Expandable page & relevance score cards
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.js
└── docker-compose.yml
```

---

## 4. Step-by-Step Local Setup

### Step 1: Configure Environment Variables
```bash
cd backend
cp .env.example .env
```
Edit `backend/.env` and set your API key (`GOOGLE_API_KEY` for `LLM_PROVIDER=gemini`, or `OPENAI_API_KEY` for `LLM_PROVIDER=openai`).

### Step 2: Run the FastAPI Backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
Interactive Swagger docs are available at `http://localhost:8000/docs`.

### Step 3: Run Backend Tests
```bash
cd backend
pytest -v
```

### Step 4: Run the React.js Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser. Vite proxies `/api` and `/health` requests directly to `http://127.0.0.1:8000`.

### Option B: Run Everything with Docker Compose
```bash
docker compose up --build
```
Access the app at `http://localhost:3000`.

---

## 5. API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service status, active provider/model, document & vector counts |
| `POST` | `/api/v1/documents/upload` | Multipart PDF upload, SHA-256 dedup, chunking & Chroma indexing |
| `GET` | `/api/v1/documents` | Lists all indexed PDFs and total chunk count |
| `DELETE` | `/api/v1/documents/{document_id}` | Deletes document metadata, Chroma vectors, and stored PDF |
| `POST` | `/api/v1/chat` | Synchronous grounded RAG Q&A returning answer + `SourceCitation[]` |
| `POST` | `/api/v1/chat/stream` | Server-Sent Events (`metadata`, `token`, `done`) streaming Q&A |

---

## 6. Interview Showcase Q&A

**Q1: How did you prevent LLM hallucinations in your RAG pipeline?**
> Three layers work together: (1) Cosine similarity threshold gating (`RELEVANCE_SCORE_THRESHOLD`) short-circuits retrieval if no chunk is sufficiently relevant, refusing to guess; (2) XML-delimited `<retrieved_context>` tags paired with a strict grounding system prompt instructing the model to answer *only* from provided excerpts or explicitly refuse; and (3) Low generation temperature (`0.1`) plus mandatory `[filename, Page X]` inline citations verified against returned `SourceCitation` cards in the UI.

**Q2: Why did you choose `chunk_size=1000` and `chunk_overlap=200` with `RecursiveCharacterTextSplitter`?**
> `RecursiveCharacterTextSplitter` splits on semantic boundaries in priority order (`\n\n`, `\n`, `. `, ` `) rather than cutting mid-sentence. A 1000-character chunk (~180–220 tokens) keeps vector embeddings focused on a single topic, while a 20% overlap (200 chars) preserves cross-boundary context (e.g., sentences or clauses split across chunk edges).

**Q3: Why configure ChromaDB with `hnsw:space = cosine` instead of default L2?**
> Default L2 Euclidean distance depends on vector magnitude and can yield unintuitive or negative LangChain relevance scores. Cosine similarity normalizes to `[0, 1]` regardless of embedding magnitude, making threshold-based filtering consistent across models.

**Q4: What happens if someone switches `LLM_PROVIDER` mid-session?**
> Embeddings define the vector space geometry (e.g., Gemini `text-embedding-004` vs OpenAI `text-embedding-3-small` differ in dimensionality and latent space), so the vector store must be queried with the same embedding model used during ingestion. The chat completion model, however, can be swapped per request via the Factory Pattern.

**Q5: How would you scale this from a single-node prototype to 10M+ document chunks?**
> Replace local `DocumentRegistry` JSON with PostgreSQL, swap embedded ChromaDB for a managed vector database (Qdrant / pgvector / Pinecone) with tenant/user namespace filtering, offload PDF parsing + embedding to an async worker queue (Celery / ARQ + Redis), and add hybrid search (BM25 + dense vectors) plus a cross-encoder reranker (e.g., Cohere Rerank) before the LLM context window.
