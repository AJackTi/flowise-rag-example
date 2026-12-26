> 🌐 **Language:** **English** | [Tiếng Việt](README.vi.md)

# Flowise v3.1 Visual RAG Example (`flowise-rag-example`)

> **Project #3 / 9 in the hands-on RAG Mastery Series (one standalone repo per framework):**
> Learn **Visual Low-Code RAG + REST/SSE API** with **Flowise v3.1** — decoupling **Document Stores** (loading, chunking, FAISS indexing) from **Chatflows** (retrieval, conversational memory, REST/SSE API). Runs in **1 lightweight Docker container (~400–700 MB RAM)** on a 16 GB laptop and includes an **offline mock-server demo** so you can explore the entire API lifecycle before pulling Docker.

```text
data/docs/*.md (Skyline Tech Handbook)
   │
   ▼  UI Document Stores   OR   POST /api/v1/document-store/upsert/{storeId}
┌─────────────────────────────────────────────────────────────────────────┐
│ Flowise Document Store (Text File -> Recursive Splitter -> FAISS)       │
│  • Inspect chunks via UI or GET /document-store/chunks/{store}/{doc}    │
│  • Debug raw retrieval: POST /document-store/vectorstore/query          │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Flowise RAG Chatflow (flows/rag-chatflow-{ollama,openai}.json)          │
│  Document Store (Vector) -> Conversational Retrieval QA Chain           │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
  POST /api/v1/prediction/{chatflowId} (JSON or SSE streaming + sourceDocuments)
  GET / DELETE /api/v1/chatmessage/{chatflowId}?sessionId=...
```

---

## 1. Five Core Flowise RAG Concepts You Will Master

1. **Decoupling Document Stores from Chatflows:** Instead of mixing ingestion into the chat graph, Flowise v3 centralizes knowledge inside **Document Stores** — letting you preview chunks, automate API upserts independently, and reuse one knowledge base across multiple chatbots.
2. **LLM-Free Retrieval Debugging (`/vectorstore/query`):** Run `.venv/bin/python -m flowise_rag query "..."` to verify FAISS returns the right passages before tuning prompts or blaming the LLM.
3. **One-Click JSON Chatflow Import:** Ready-to-import templates [flows/rag-chatflow-ollama.json](flows/rag-chatflow-ollama.json) and [flows/rag-chatflow-openai.json](flows/rag-chatflow-openai.json) wire the clean 3-node Flowise v3 flow (`Document Store (Vector)` + LLM → `Conversational Retrieval QA Chain`) with `returnSourceDocuments: true`.
4. **Native Flowise v3.1 SSE Streaming:** Flowise wraps Server-Sent Events as `message:\ndata:{"event":"token"|"sourceDocuments"|"metadata"|"end"|"error","data":...}\n\n` — `src/flowise_rag/client.py` streams tokens while capturing `sourceDocuments` and session metadata, raises an error if the stream aborts or ends early, and accepts the plain JSON reply Flowise sends when a chatflow cannot stream.
5. **Server-Side Session Memory (`overrideConfig.sessionId`):** Maintain multi-turn context server-side and inspect or clear session history via `/api/v1/chatmessage/{chatflowId}`.

---

## 2. Try It in 5 Seconds (Offline Mode — Zero Docker Needed)

```bash
# 1. Create a minimal .venv (httpx + python-dotenv only, ~30 MB)
make setup

# 2. Run the full 7-step API lifecycle (ping -> stores -> upsert -> chunks -> query -> SSE ask -> clear session)
make demo-offline
```

`make demo-offline` launches an ephemeral Flowise v3.1 simulator bound strictly to `127.0.0.1`, exercises all 7 API steps against `data/docs/`, and shuts down automatically.

---

## 3. Running Real Flowise Locally (Single-Container Docker Compose)

### Step 1: Start Flowise on Loopback `127.0.0.1:3000`
```bash
cp .env.example .env
make up
```
The container uses the `3.1.3` image, because the `3.1.4` image crashes at startup. If you already have a `.env`, set `FLOWISE_IMAGE_TAG=3.1.3` there. On Linux, `make up` changes the owner of `./flowise-data` to UID 1000, the user the container runs as, so you may need `sudo` to edit or delete it.

*(Or run natively with Node.js: `npx flowise start` — when running natively outside Docker, point Ollama nodes to `http://127.0.0.1:11434` instead of `http://host.docker.internal:11434`.)*

Open **http://127.0.0.1:3000**, create your initial admin account, then go to **Settings → API Keys**, generate a key, and paste it into `FLOWISE_API_KEY` inside `.env`.

### Step 2: Create a Document Store (FAISS persisted in `./flowise-data`)
1. Go to **Document Stores → Add New** and name it `Skyline Tech Handbook`.
2. Add **Document Loader → Text File**, upload the 4 files from `data/docs/` (`leave_policy.md`, `expense_guide.md`, `it_support.md`, `remote_work.md`), and configure **Recursive Character Text Splitter** (`chunkSize=500`, `chunkOverlap=80`).
3. Configure **Embeddings** & **Vector Store**:
   * *Free local Ollama on macOS:* choose **Ollama Embeddings** (`Base URL = http://host.docker.internal:11434`, `Model = nomic-embed-text`; start `ollama serve` on the host first).
   * *OpenAI:* create an OpenAI credential in Flowise UI and select **OpenAI Embeddings** (`text-embedding-3-small`).
   * Choose **Vector Store → Faiss**, set `Base Path = /home/node/.flowise/faiss-skyline-ollama` *(or `/home/node/.flowise/faiss-skyline-openai`)*, and click **Upsert** (store status becomes `UPSERTED`).
   * *(Production tip: for incremental deduplication with a Record Manager, point to a dedicated Qdrant or Chroma service.)*
4. Copy the **Document Store ID** into `FLOWISE_STORE_ID` in `.env`, then run `.venv/bin/python -m flowise_rag stores --store-id <store_id>` to copy the **Loader/Doc ID** into `FLOWISE_DOC_ID` so `upsert` reuses your configured Embeddings + FAISS store. `upsert` needs this ID: without it Flowise does not know which vector store to use.

### Step 3: Import a Ready-Made RAG Chatflow (1 Click)
1. Go to **Chatflows → Add New → gear icon (top right) → Load Chatflow**.
2. Choose:
   * `flows/rag-chatflow-ollama.json` *(3 nodes: `Document Store (Vector)` + `ChatOllama` `qwen2.5:3b` via `http://host.docker.internal:11434` → `Conversational Retrieval QA Chain`)*, or
   * `flows/rag-chatflow-openai.json` *(3 nodes: `Document Store (Vector)` + `ChatOpenAI` `gpt-4o-mini` → `Conversational Retrieval QA Chain`; attach your OpenAI credential on `ChatOpenAI`)*.
3. On the **Document Store (Vector)** (`documentStoreVS`) node, select `Skyline Tech Handbook` (`UPSERTED`), click **Save**, and copy the **Chatflow ID** from the browser URL into `FLOWISE_CHATFLOW_ID` in `.env`.

---

## 4. Five CLI Labs Against Live Flowise

```bash
# Lab 1: Verify health & inspect Document Stores / Chatflows
make ping
make stores
make chatflows

# Lab 2: Automate document upserts via API (with JSON metadata; set FLOWISE_DOC_ID or --doc-id)
.venv/bin/python -m flowise_rag upsert --metadata '{"dept":"hr-it","version":"2026"}'
# Each upsert rewrites the whole Faiss index with that one loader's chunks, so upload every file together.
# `--no-replace` adds a new loader, but Faiss then searches only that one. To append, use Qdrant or Chroma.

# Lab 3: Inspect parsed chunks (replace <loader_id> from `stores --store-id ...`)
.venv/bin/python -m flowise_rag chunks --file-id <loader_id> --page 1

# Lab 4: Debug raw vector retrieval without calling an LLM
.venv/bin/python -m flowise_rag query "What is the annual EXP-LEARN training budget?"

# Lab 5: Stream RAG predictions (SSE) with sourceDocuments & manage session history
# Flowise's Text File loader does not record file names, so sources show as `blob`; use the passage preview to identify them.
.venv/bin/python -m flowise_rag ask "How many annual leave days do full-time employees get?" --session-id s1 --stream
.venv/bin/python -m flowise_rag messages --session-id s1
.venv/bin/python -m flowise_rag clear-session --session-id s1
```

---

## 5. Testing & Security Practices

```bash
make test
```

* `docker-compose.yml` pins `flowiseai/flowise:3.1.3`, runs as non-root `UID 1000`, and binds strictly to **`127.0.0.1:3000:3000`** (never exposed to LAN).
* Zero API keys in `.env.example`, `docker-compose.yml`, or `flows/*.json`; `FlowiseAPIError` automatically redacts Bearer tokens (`[REDACTED]`).
* Multipart uploads enforce directory containment (`Path.resolve().is_relative_to`), symlink deduplication, 10 MB size limit, and single-loader-family validation (no mixing `.pdf` with `.md`/`.txt`).

---

## 6. Official References & Next Project

* **Official Flowise Repository:** [FlowiseAI/Flowise](https://github.com/FlowiseAI/Flowise)
* **Official Flowise Documentation:** [Flowise Docs](https://docs.flowiseai.com/)
* **Next in series (#4/9):** [anythingllm-rag-example](https://github.com/AJackTi/anythingllm-rag-example) — single-container Private RAG Workspace + Embedded LanceDB & Developer REST API.

## License

[MIT](LICENSE)
