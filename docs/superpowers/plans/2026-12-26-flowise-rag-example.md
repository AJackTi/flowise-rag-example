# `flowise-rag-example` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (Native inline execution selected) or superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** Build and publish Project #3 (`flowise-rag-example`) as a standalone visual RAG workflow & API learning repo for **Flowise v3.1.4** — including single-container loopback `docker-compose.yml`, two ready-to-import Chatflow JSON templates (Ollama & OpenAI), 4 Skyline Tech bilingual Markdown docs, a typed Python `httpx` REST/SSE client CLI, an ephemeral loopback mock server (`demo-offline`), Vietnamese learning guide, and full offline tests at `https://github.com/AJackTi/flowise-rag-example`.

**Architecture:** Five focused Python modules under `src/flowise_rag/` (`config`, `files`, `client`, `mock_server`, `cli`) backed by `httpx` and `python-dotenv`, paired with hardened Docker Compose (`flowiseai/flowise:3.1.4` on `127.0.0.1:3000:3000`) and two Flowise v3 Chatflow JSON templates (`flows/rag-chatflow-ollama.json`, `flows/rag-chatflow-openai.json`). All verification runs strictly offline via `httpx.MockTransport` and the loopback `127.0.0.1` mock server.

**Tech Stack:** Python 3.13.5 (`venv`), `httpx>=0.28.0,<1.0.0`, `python-dotenv>=1.2.0,<2.0.0`, `pyyaml>=6.0,<7.0` (dev), `pytest>=9.0.0,<10.0.0` (dev), Docker Compose (`flowiseai/flowise:3.1.4`), `git`, `gh`.

**Spec:** [docs/superpowers/specs/2026-12-26-flowise-rag-example-design.md](../specs/2026-12-26-flowise-rag-example-design.md)

## Global Constraints

- Standalone repo (`flowise-rag-example`) pushed publicly to `https://github.com/AJackTi/flowise-rag-example`; never touch `ragflow-example`, `langchain-rag-example`, or `langgraph-rag-example`.
- Strictly single-container `docker-compose.yml` pinned to `flowiseai/flowise:3.1.4` (overridable via `FLOWISE_IMAGE_TAG`), binding strictly to `127.0.0.1:3000:3000` (never `0.0.0.0`), with `./flowise-data` gitignored and `host.docker.internal:host-gateway` for local macOS Ollama access.
- Every endpoint and SSE envelope (`message:\ndata:{"event":...,"data":...}\n\n`) matches verified Flowise v3.1.4 upstream routes.
- Security rules: blank secrets in `.env.example`, non-mutating `dotenv_values()` loading + `RAG_ENV_FILE`, strict `http`/`https` base URL check, finite positive timeout, `FlowiseAPIError` never echoes Bearer tokens, strict `Path.resolve().is_relative_to()` + internal symlink deduplication + extension allowlist + 10 MB upload cap + single-loader-family check (no mixing `.pdf` with `.md`/`.txt`), loopback-only mock server (`127.0.0.1`), zero `pickle`, zero local workstation paths in tracked docs.
- Strictly offline verification during build (no live Docker pulls/runs).

## Review Focus

1. **Bearer token sanitization in errors & logs:** HTTP 401/403/500 responses or connection errors in `FlowiseClient` must raise `FlowiseAPIError` without ever leaking `Authorization: Bearer ...` secrets (pinned in Task 3).
2. **Multipart upsert loader mismatch, path traversal, internal symlink dedup, and size limit:** Mixing `.pdf` with `.md`/`.txt` in one upsert must fail fast with a clear `ValueError`; `../` escapes, internal symlinks to dotfiles/binaries, duplicate internal symlinks, and files exceeding `max_upload_bytes` must be safely rejected/deduplicated before any HTTP request is sent (pinned in Task 1 & Task 3).
3. **Flowise SSE streaming edge cases (`message:\ndata:{...}` framing, multi-line chunks, `error` events, truncated streams):** `predict_stream()` must accurately accumulate `token` deltas, capture `sourceDocuments` & `metadata`, tolerate keep-alive/blank lines and both Flowise JSON-envelope & standard SSE framing, and raise `FlowiseAPIError` on `{"event": "error", ...}` (pinned in Task 3).
4. **Hardened Docker Compose & clean Chatflow templates:** `docker-compose.yml` must contain exactly 1 service, pinned non-`latest` default tag, `127.0.0.1:3000:3000` loopback bind, and zero hardcoded API keys; both `flows/rag-chatflow-{ollama,openai}.json` must parse as valid Flowise JSON with expected nodes/edges and zero embedded credentials (pinned in Task 2).
5. **Loopback mock server lifecycle & CLI error handling:** `MockFlowiseServer` must bind strictly to `127.0.0.1` on an ephemeral port (`0`), clean up cleanly via context manager even on exceptions, and `cli.py` must validate missing IDs (`store_id`/`chatflow_id`), invalid `--metadata` JSON, and blank questions cleanly (pinned in Task 4).

---

## File Structure

```text
flowise-rag-example/
├── .env.example
├── .gitignore
├── Makefile
├── README.md
├── docker-compose.yml
├── pyproject.toml
├── docs/superpowers/
│   ├── specs/2026-12-26-flowise-rag-example-design.md
│   └── plans/2026-12-26-flowise-rag-example.md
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
    ├── test_assets_and_compose.py
    ├── test_client.py
    └── test_cli_and_mock_server.py
```

---

### Task 1: Project Scaffold, Config Validation & Safe Upload File Collector

**Files:**
- Create: `.gitignore`, `.env.example`, `pyproject.toml`, `src/flowise_rag/__init__.py`, `src/flowise_rag/config.py`, `src/flowise_rag/files.py`
- Test: `tests/test_config_and_files.py`

**Interfaces:**
- Produces:
  - `ConfigError(ValueError)`, `Settings` (`base_url`, `api_key`, `chatflow_id`, `store_id`, `doc_id`, `docs_dir`, `timeout_seconds`, `max_upload_bytes`), `load_settings(env_file: Path | None = None) -> Settings`
  - `UnsafePathError(ValueError)`, `TEXT_UPLOAD_EXTENSIONS`, `PDF_UPLOAD_EXTENSIONS`, `ALLOWED_UPLOAD_EXTENSIONS`, `resolve_safe_file(path, base_dir, max_bytes) -> Path`, `collect_safe_files(docs_dir, max_bytes) -> list[Path]`, `infer_loader_name(paths) -> str`

- [ ] **Step 1:** Create scaffold + `.venv` + install `-e ".[dev]"`.
- [ ] **Step 2:** Write failing tests in `tests/test_config_and_files.py` covering defaults, non-mutating `.env`, bad URL schemes, `NaN`/non-positive timeout, traversal/external+internal symlinks, canonical symlink dedup, file size limit rejection, and `infer_loader_name` (`textFile`, `pdfFile`, mixed-extension error).
- [ ] **Step 3:** Verify RED, implement `config.py` and `files.py`, verify GREEN, commit.

---

### Task 2: Single-Container Docker Compose, Flowise Chatflow Templates & Skyline Tech Corpus

**Files:**
- Create: `docker-compose.yml`, `flows/rag-chatflow-ollama.json`, `flows/rag-chatflow-openai.json`, `data/docs/{leave_policy,expense_guide,it_support,remote_work}.md`
- Test: `tests/test_assets_and_compose.py`

**Interfaces:**
- Produces: validated single-container `docker-compose.yml`, 2 importable Flowise v3 Chatflow JSON templates, 4 bilingual Skyline Tech docs.

- [ ] **Step 1:** Write failing validation tests in `tests/test_assets_and_compose.py` asserting single-service Compose, pinned `3.1.4` default tag, `127.0.0.1:3000:3000` loopback bind, `host.docker.internal` mapping, valid Chatflow JSON schema (`documentStore`, `conversationalRetrievalQAChain`, `chatOllama`/`chatOpenAI`, zero embedded API keys), and 4 non-empty Skyline Tech docs.
- [ ] **Step 2:** Verify RED, create Compose, templates, and docs, verify GREEN, commit.

---

### Task 3: Typed Flowise v3.1.4 REST & SSE Client (`client.py`)

**Files:**
- Create: `src/flowise_rag/client.py`
- Test: `tests/test_client.py`

**Interfaces:**
- Consumes: `Settings` (`config.py`), `resolve_safe_file`, `infer_loader_name` (`files.py`)
- Produces: `FlowiseAPIError`, `DocumentStoreSummary`, `UpsertResult`, `ChunkPage`, `VectorQueryResult`, `ChatflowSummary`, `SourceDocument`, `PredictionResult`, `StreamEvent`, `ChatMessage`, `FlowiseClient`

- [ ] **Step 1:** Write failing `httpx.MockTransport` tests in `tests/test_client.py` covering all 12 Flowise v3.1.4 methods, multipart `files` + JSON `loader`/`splitter`/`metadata`/`docId` form fields, SSE parsing (`message:\ndata:{"event":"token"|"sourceDocuments"|"metadata"|"end"|"error"}` + standard SSE `event:` framing), and Bearer token redaction in `FlowiseAPIError`.
- [ ] **Step 2:** Verify RED, implement `client.py`, verify GREEN, commit.

---

### Task 4: Loopback Mock Flowise Server, CLI & `Makefile`

**Files:**
- Create: `src/flowise_rag/mock_server.py`, `src/flowise_rag/cli.py`, `src/flowise_rag/__main__.py`, `Makefile`
- Test: `tests/test_cli_and_mock_server.py`

**Interfaces:**
- Consumes: `Settings`, `load_settings`, `ConfigError` (`config.py`), `collect_safe_files`, `resolve_safe_file`, `UnsafePathError` (`files.py`), `FlowiseClient`, `FlowiseAPIError` (`client.py`)
- Produces: `MockFlowiseServer` (context manager binding strictly to `127.0.0.1` port `0`), CLI `main(argv)` supporting `ping`, `stores`, `upsert`, `chunks`, `query`, `chatflows`, `ask`, `chat`, `messages`, `clear-session`, `demo-offline`.

- [ ] **Step 1:** Write failing tests in `tests/test_cli_and_mock_server.py` covering loopback binding (`127.0.0.1`), full `demo-offline` lifecycle, individual CLI commands against `MockFlowiseServer`, blank question / invalid `--metadata` JSON / missing ID error exits, and clean shutdown.
- [ ] **Step 2:** Verify RED, implement `mock_server.py`, `cli.py`, `__main__.py`, `Makefile`, verify GREEN, commit.

---

### Task 5: Vietnamese Learning Guide (`README.md`), Verification, Independent Review & GitHub Publish

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Write comprehensive Vietnamese `README.md` covering Flowise v3 visual RAG architecture (Document Store + FAISS vs Chatflow + Prediction API), Docker Compose (`127.0.0.1:3000`) & `npx flowise start`, Ollama (`host.docker.internal:11434`) & OpenAI setup, 1-click Chatflow import, 5 CLI labs (`make demo-offline` + live server), security notes, and upstream references (`FlowiseAI/Flowise`).
- [ ] **Step 2:** Run full verification (`pytest -v`, `make demo-offline`, security/privacy checks), commit `README.md`.
- [ ] **Step 3:** Dispatch fresh independent whole-branch Code Reviewer (`code-reviewer.md`), apply ONE TDD fix pass for any Critical/Important findings, re-verify full suite, clean up SDD workspace, create & push public GitHub repo `https://github.com/AJackTi/flowise-rag-example`, and verify `gh repo view`.
