# Design Document: `flowise-rag-example` (Project #3 of 8)

- **Date:** 2026-12-26
- **Target Local Directory:** `<RAG-root>/flowise-rag-example` (sibling standalone repo next to `langchain-rag-example` & `langgraph-rag-example`)
- **Target GitHub Repo:** `https://github.com/AJackTi/flowise-rag-example` (public, standalone)
- **Project Sequence Context:** Project #3 of 8 strictly independent RAG learning repos (`LangChain` [done] → `LangGraph` [done] → **`Flowise`** → `AnythingLLM` → `Pathway` → `PrivateGPT` → `Dify`; `RAGFlow` already exists separately).

---

## 1. Intent & Why

After mastering code-first Linear RAG (Project #1 LangChain) and Cyclic Agentic RAG (Project #2 LangGraph), **Project #3 (`flowise-rag-example`)** teaches the **Visual Low-Code RAG Workflow + API-first Engine** paradigm using **Flowise v3.1.x**:
1. **Visual RAG Separation of Concerns:** Flowise v3 decouples **Document Stores** (loaders, splitters, embeddings, vector stores, record managers, visual chunk inspection) from **Chatflows / Agentflows** (runtime retrieval, conversational memory, prompt template, LLM, REST & SSE Prediction API).
2. **Production Integration Pattern:** Teams prototype & tune RAG visually on the Flowise canvas (`http://127.0.0.1:3000`) and integrate it into backend apps via Flowise's **v1 REST & SSE APIs** (`/api/v1/document-store/upsert/{id}`, `/api/v1/document-store/vectorstore/query`, `/api/v1/prediction/{id}`, `/api/v1/chatmessage/{id}`).
3. **Zero-Friction Learning on Apple M1 Pro (16 GB RAM):** Runs cleanly as **1 lightweight Docker container** (~400–700 MB RAM, bound strictly to `127.0.0.1:3000:3000`) OR via `npx flowise start`, AND includes an **offline mock-server demo (`make demo-offline`)** so the learner can test every single CLI workflow immediately even before starting Docker!

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Clean, hardened single-container `docker-compose.yml`** pinned to `flowiseai/flowise:3.1.4` (overridable via `FLOWISE_IMAGE_TAG`), listening strictly on `127.0.0.1:3000:3000` (never `0.0.0.0`), persisting SQLite/storage in `./flowise-data` (gitignored), with `extra_hosts: host.docker.internal:host-gateway` so Flowise inside Docker can call local macOS Ollama cleanly.
2. **Two ready-to-import Visual RAG Chatflow templates (`flows/rag-chatflow-ollama.json` & `flows/rag-chatflow-openai.json`)** plus a clear Vietnamese step-by-step UI guide showing how to wire:
   - **Document Store** (strictly single-container friendly: `Text File` loader → `RecursiveCharacterTextSplitter` → Ollama/OpenAI Embeddings → **FAISS** persisted in `./flowise-data/faiss`, with `In-Memory` noted for quick tests and external Chroma/Qdrant + Record Manager documented as the production upgrade path)
   - **Chatflow** (`Document Store` Retriever + `ChatOllama` [`http://host.docker.internal:11434`, `qwen2.5:3b`] or `ChatOpenAI` [`gpt-4o-mini`, via Flowise Credentials] + `Conversational Retrieval QA Chain` with grounded Vietnamese system prompt + `Return Source Documents = true`)
3. **Dedicated 4-document bilingual corpus (`data/docs/`)** for a fictional company handbook (**Skyline Tech**: `leave_policy.md`, `expense_guide.md`, `it_support.md`, `remote_work.md`) ready for UI upload OR programmatic API upsert.
4. **Typed, zero-bloat Python Flowise v3.1.4 REST/SSE Client & CLI (`src/flowise_rag/`)** using only `httpx` + `python-dotenv` (~30 MB RAM, installs in seconds):
   - Verified upstream v3.1.4 endpoints:
     - `GET /api/v1/ping`
     - `GET /api/v1/document-store/store` & `GET /api/v1/document-store/store/{storeId}`
     - `POST /api/v1/document-store/upsert/{storeId}` (single multipart `files` upload with strict path-traversal/symlink/extension/file-size validation; supports either updating an existing UI loader via `--doc-id` / `FLOWISE_DOC_ID` OR passing auto-selected loader JSON (`textFile` for `.md`/`.txt`, `pdfFile` for `.pdf` — explicitly rejecting mixed `.pdf` + `.md`/`.txt` batches in a single call) + `recursiveCharacterTextSplitter` config + optional `--metadata` JSON + `replaceExisting`)
     - `POST /api/v1/document-store/refresh/{storeId}`
     - `GET /api/v1/document-store/chunks/{storeId}/{fileId}/{pageNo}`
     - `POST /api/v1/document-store/vectorstore/query` (debug raw vector retrieval without invoking an LLM!)
     - `GET /api/v1/chatflows`
     - `POST /api/v1/prediction/{chatflowId}` (both non-streaming JSON and live Flowise SSE `message:\ndata:{"event":"token"|"sourceDocuments"|"metadata"|"error"|"end",...}\n\n` streaming!)
     - `GET` & `DELETE /api/v1/chatmessage/{chatflowId}?sessionId=...` (inspect & clean up multi-turn session history)
5. **Built-in offline loopback demo & comprehensive offline `pytest` suite:**
   - `make demo-offline` runs every CLI command (`ping`, `stores`, `upsert`, `chunks`, `query`, `chatflows`, `ask`, `ask --stream`, `messages`, `clear-session`) against a lightweight in-process/loopback (`127.0.0.1`) Flowise v3.1.4 simulator so everything can be experienced & verified offline in <2 seconds without starting Docker!
   - Full offline `pytest` suite using `httpx.MockTransport` + loopback server testing every endpoint, SSE parser edge case, error handling (never leaking Bearer tokens), path/symlink/size guards, `docker-compose.yml` security invariants, and Chatflow JSON schema validity.
6. **Comprehensive Vietnamese `README.md`** teaching Flowise's visual RAG architecture, Docker vs `npx` setup, Ollama (`host.docker.internal:11434`) & OpenAI setup, 5 hands-on labs, and official upstream links (`FlowiseAI/Flowise`).
7. **Standalone public GitHub repository:** `https://github.com/AJackTi/flowise-rag-example`, published after all offline tests, CLI smoke checks, security/privacy audits, and independent whole-branch review pass.

### Non-Goals
- No custom web frontend or proxy server around Flowise (Flowise already ships its own visual canvas at `http://127.0.0.1:3000`; our repo provides Docker Compose + importable Chatflow JSON + Python API client CLI).
- No live Docker container startup or image pull during automated build verification (keeps build fast, deterministic, and offline — avoids pulling a ~2–3 GB Docker image silently).
- No sharing code with `langchain-rag-example`, `langgraph-rag-example`, or `ragflow-example`.

### Anti-Goals
- **Exposing Flowise to LAN (`0.0.0.0:3000`):** `docker-compose.yml` MUST bind `127.0.0.1:3000:3000` only and enforce API key auth in docs/examples.
- **Inventing Flowise API paths or wrong SSE framing:** Every endpoint and SSE envelope (`data:{"event":...,"data":...}`) MUST match verified Flowise v3.1.4 source code (`packages/server/src/routes/` & `SSEStreamer.ts`).
- **Leaking Bearer tokens in logs or error messages:** `FlowiseAPIError` MUST sanitize headers and never echo `Authorization` values.

---

## 3. Constraints

- **Hardware:** macOS Apple Silicon (M1 Pro, 16 GB RAM).
- **Toolchain:** Python 3.13.5 isolated `.venv`, `httpx>=0.28.0,<1.0.0`, `python-dotenv>=1.2.0,<2.0.0`, `pyyaml>=6.0,<7.0` (dev/test validation of `docker-compose.yml`), `pytest>=9.0.0,<10.0.0`, `git`, `gh`.
- **Docker:** `flowiseai/flowise:3.1.4` (single container, loopback `127.0.0.1:3000:3000`, non-committed `./flowise-data` volume).
- **Security hygiene:**
  - Blank secrets in `.env.example` (`FLOWISE_API_KEY=`), `.env` and `flowise-data/` gitignored, non-mutating `dotenv_values()` loading + `RAG_ENV_FILE`.
  - Strict `FLOWISE_BASE_URL` scheme validation (`http`/`https` only), finite positive `FLOWISE_TIMEOUT_SECONDS`.
  - Strict `Path.resolve().is_relative_to(base_dir.resolve())` boundary validation + internal symlink deduplication & extension check (`.md`, `.txt`, `.pdf`) + per-file size limit (default 10 MB) on multipart `upsert` uploads.
  - Zero `pickle`, zero hardcoded secrets, zero local workstation paths in tracked files.

---

## 4. Approaches Considered

1. **Approach 1 (Selected by user in conversation): Standalone lean `flowise-rag-example` repository on `AJackTi`**
   - *Design:* Single-container loopback `docker-compose.yml` + importable RAG Chatflow JSON template + 4-doc Skyline Tech bilingual corpus + typed Flowise v3.1.4 Python REST/SSE client CLI + offline mock demo + Vietnamese guide.
   - *Trade-offs:* Tiny footprint (~50 KB git repo, ~30 MB `.venv`), directly teaches both visual canvas setup and programmatic API integration, testable offline in <2s; requires user to run `docker compose up -d` (or `npx flowise start`) to interact with the real visual UI.
2. **Approach 2 (Rejected):** Fork `FlowiseAI/Flowise` monorepo (~55.6k stars, TypeScript pnpm monorepo requiring heavy Node build).
   - *Trade-offs:* Bloats disk and slows down learning; user selected Approach 1.

---

## 5. Architecture & Decided Design (`flowise-rag-example`)

### 5.1 Repository Layout
```text
flowise-rag-example/
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── docker-compose.yml
├── pyproject.toml
├── data/docs/
│   ├── leave_policy.md
│   ├── expense_guide.md
│   ├── it_support.md
│   └── remote_work.md
├── flows/
│   ├── rag-chatflow-ollama.json
│   └── rag-chatflow-openai.json
├── src/flowise_rag/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── files.py
│   ├── client.py
│   ├── mock_server.py
│   └── cli.py
└── tests/
    ├── test_config_and_files.py
    ├── test_client.py
    ├── test_assets_and_compose.py
    └── test_cli_and_mock_server.py
```

### 5.2 Module Contracts (`src/flowise_rag/`)
1. **`config.py`**:
   - `ConfigError(ValueError)`
   - `Settings` dataclass: `base_url: str` (default `http://127.0.0.1:3000`, trailing slash stripped, validated `http`/`https` with non-empty host), `api_key: str | None` (optional for local unauthenticated setups), `chatflow_id: str | None`, `store_id: str | None`, `doc_id: str | None` (`FLOWISE_DOC_ID`, optional loader ID for replacing an existing UI loader), `docs_dir: Path` (`data/docs`), `timeout_seconds: float` (default `60.0`, finite & `> 0`), `max_upload_bytes: int` (default `10 * 1024 * 1024`).
   - `load_settings(env_file: Path | None = None) -> Settings` using `dotenv_values()` (never mutates `os.environ`) + `RAG_ENV_FILE`.
2. **`files.py`**:
   - `UnsafePathError(ValueError)`, `TEXT_UPLOAD_EXTENSIONS = frozenset({".md", ".txt"})`, `PDF_UPLOAD_EXTENSIONS = frozenset({".pdf"})`, `ALLOWED_UPLOAD_EXTENSIONS = TEXT_UPLOAD_EXTENSIONS | PDF_UPLOAD_EXTENSIONS`.
   - `resolve_safe_file(path: Path, base_dir: Path, max_bytes: int) -> Path`: enforces `resolved.is_relative_to(base_dir.resolve())`, non-hidden relative path, allowed extension, regular file, and `size <= max_bytes`.
   - `collect_safe_files(docs_dir: Path, max_bytes: int) -> list[Path]`: walks `docs_dir`, deduplicates canonical targets (blocks internal symlink duplication), enforces `resolve_safe_file` on every entry.
   - `infer_loader_name(paths: list[Path]) -> str`: returns `"textFile"` when all files are `.md`/`.txt`, `"pdfFile"` when all files are `.pdf`, and raises `ValueError` if a single upsert mixes PDF and text/Markdown files (preventing Flowise loader mismatch errors).
3. **`client.py`**:
   - `FlowiseAPIError(RuntimeError)` with `status_code: int`, `endpoint: str`, `detail: str` (never includes `Authorization` header/token).
   - Typed dataclasses: `DocumentStoreSummary`, `UpsertResult`, `ChunkPage`, `VectorQueryResult`, `ChatflowSummary`, `SourceDocument`, `PredictionResult`, `StreamEvent`, `ChatMessage`.
   - `FlowiseClient(settings: Settings, http_client: httpx.Client | None = None)` (supports context manager):
     - Sends `Authorization: Bearer <api_key>` when `api_key` is set.
     - Implements all 11 Flowise v3.1.4 methods (`ping`, `list_document_stores`, `get_document_store`, `upsert_document_files`, `refresh_document_store`, `list_chunks`, `query_vector_store`, `list_chatflows`, `predict`, `predict_stream`, `get_chat_messages`, `delete_chat_messages`).
     - `predict_stream` parses Flowise's exact SSE format (`data:{"event":...,"data":...}`) AND standard `event:`/`data:` frames, yielding `StreamEvent(event, data)` and raising `FlowiseAPIError` if Flowise emits `{"event": "error", ...}`.
4. **`mock_server.py`**:
   - Minimal loopback (`127.0.0.1`, port `0` ephemeral) Flowise v3.1.4 HTTP+SSE simulator using Python stdlib `http.server.ThreadingHTTPServer` (explicitly bound to `127.0.0.1`, never `0.0.0.0`, strictly for `demo-offline` and offline integration tests!).
   - Supports `/api/v1/ping`, `/api/v1/document-store/store`, `/api/v1/document-store/upsert/{id}`, `/api/v1/document-store/chunks/{storeId}/{fileId}/{pageNo}`, `/api/v1/document-store/vectorstore/query`, `/api/v1/chatflows`, `/api/v1/prediction/{id}` (both JSON and Flowise SSE `message:\ndata:{"event":...}\n\n`!), and `/api/v1/chatmessage/{id}` (`GET`/`DELETE`).
5. **`cli.py` & `Makefile`**:
   - Subcommands via `python -m flowise_rag`:
     - `ping`
     - `stores [--store-id ...]`
     - `upsert [--store-id ...] [--docs-dir ...] [--file ...] [--doc-id ...] [--chunk-size 500] [--chunk-overlap 80] [--metadata '{"env":"demo"}'] [--replace / --no-replace]`
     - `chunks --store-id ... --file-id ... [--page 1]`
     - `query "<query>" [--store-id ...]`
     - `chatflows`
     - `ask "<question>" [--chatflow-id ...] [--session-id ...] [--stream] [--no-sources]`
     - `chat [--chatflow-id ...] [--session-id demo-1] [--stream]`
     - `messages [--chatflow-id ...] [--session-id ...]`
     - `clear-session [--chatflow-id ...] --session-id ...`
     - `demo-offline` — spins up `MockFlowiseServer` on `127.0.0.1:<ephemeral>`, runs the full 7-step Flowise RAG lifecycle (ping → list stores → upsert Skyline Tech docs → inspect chunks → raw vector query → streaming RAG ask with `sourceDocuments` → clear session), and shuts down cleanly!

### 5.3 Testing & Verification Strategy
- Strictly offline `pytest` suite (`tests/`):
  - Config & file safety tests (URL validation, finite timeout, blank `.env.example`, non-mutating `.env`, path traversal, external & internal symlink guards, max file size rejection)
  - `FlowiseClient` unit tests via `httpx.MockTransport` covering all 12 endpoints, multipart `files` payload + JSON metadata fields, SSE streaming (`token`, `sourceDocuments`, `metadata`, `end`, `error` event), and error sanitization (Bearer token never appears in exception string)
  - Asset & deployment hygiene tests: parse `docker-compose.yml` with PyYAML to assert single-service setup, pinned non-`latest` image tag (`flowiseai/flowise:3.1.4`), loopback-only port mapping (`127.0.0.1:...`), no hardcoded API keys; parse BOTH `flows/rag-chatflow-ollama.json` and `flows/rag-chatflow-openai.json` to assert valid Flowise nodes/edges structure (`documentStore`, `conversationalRetrievalQAChain`, `chatOllama`/`chatOpenAI`) and zero embedded credentials.
  - End-to-end CLI + loopback `MockFlowiseServer` smoke tests (`demo-offline` + individual CLI subcommands).

---

## 6. Calls Made by Assistant (for User Review)

1. **Docker image pinning & loopback security:** `docker-compose.yml` pins `flowiseai/flowise:3.1.4` (overridable via `FLOWISE_IMAGE_TAG`) and binds strictly to `127.0.0.1:3000:3000` (not `0.0.0.0:3000`).
2. **Client language:** Lightweight Python (`httpx` + `python-dotenv`, zero LangChain/Chroma bloat — ~30 MB `.venv`) so every API call is transparent and easy to read.
3. **Offline learning without Docker:** Includes `make demo-offline` backed by an ephemeral loopback (`127.0.0.1`) Flowise v3.1.4 simulator so you can verify and explore the entire API flow in 1 second before pulling the Docker image.
4. **Dedicated Skyline Tech corpus:** 4 fresh Vietnamese/English HR & IT policy Markdown docs so Project #3 is 100% independent from Projects #1 and #2.
5. **Publishing scope:** Includes full offline verification, independent whole-branch code review, and creating/pushing public repo `https://github.com/AJackTi/flowise-rag-example` (without silently starting Docker or pulling a multi-GB Flowise image during build).

---

## 7. Left to the Builder

- Exact wording of the 4 Skyline Tech bilingual docs (`leave_policy.md`, `expense_guide.md`, `it_support.md`, `remote_work.md`).
- Exact node positions/IDs inside `flows/rag-chatflow-ollama.json` and `flows/rag-chatflow-openai.json` matching Flowise v3's `Conversational Retrieval QA Chain` schema.
- Exact terminal formatting of CLI output and Vietnamese `README.md` walkthrough steps.
