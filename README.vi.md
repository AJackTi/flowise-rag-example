> 🌐 **Language:** [English](README.md) | **Tiếng Việt**

# Flowise v3.1 Visual RAG Example (`flowise-rag-example`)

> **Dự án #3 / 9 trong lộ trình học thực chiến RAG (mỗi thư viện một repo độc lập):**
> Học mô hình **Visual Low-Code RAG + REST/SSE API** với **Flowise v3.1** — tách biệt **Document Stores** (nạp tài liệu, chia chunk, lưu FAISS) với **Chatflows** (truy xuất, hội thoại có bộ nhớ phiên, xuất REST/SSE API), chạy chỉ bằng **1 container Docker nhẹ (~400–700 MB RAM)** trên Mac 16 GB RAM và có sẵn **chế độ demo offline** không cần Docker để test nhanh toàn bộ luồng API.

```text
data/docs/*.md (Skyline Tech Handbook)
   │
   ▼  UI Document Stores  HOẶC  POST /api/v1/document-store/upsert/{storeId}
┌─────────────────────────────────────────────────────────────────────────┐
│ Flowise Document Store (Text File -> Recursive Splitter -> FAISS)       │
│  • Soi từng chunk qua UI hoặc GET /document-store/chunks/{store}/{doc}  │
│  • Debug retrieval thuần: POST /document-store/vectorstore/query        │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Flowise RAG Chatflow (flows/rag-chatflow-{ollama,openai}.json)          │
│  Document Store (Vector) -> Conversational Retrieval QA Chain           │
└────────────────────────────────────┬────────────────────────────────────┘
                                     ▼
  POST /api/v1/prediction/{chatflowId} (JSON hoặc SSE streaming + sourceDocuments)
  GET / DELETE /api/v1/chatmessage/{chatflowId}?sessionId=...
```

---

## 1. Năm điểm cốt lõi của Flowise RAG bạn sẽ nắm vững

1. **Tách Document Store khỏi Chatflow:** Thay vì nhồi bước load/split/embed vào cùng luồng chat, Flowise v3 quản lý tri thức tập trung ở **Document Store** — cho phép xem trước từng chunk, cập nhật qua API mà không phải đụng vào Chatflow, và tái sử dụng một kho tri thức cho nhiều chatbot.
2. **Debug retrieval độc lập với LLM (`/vectorstore/query`):** Gọi trực tiếp `.venv/bin/python -m flowise_rag query "..."` để kiểm tra xem FAISS trả về đúng đoạn tài liệu chưa trước khi đổ lỗi cho LLM trả lời sai.
3. **Import Chatflow bằng JSON (1-click):** Hai file mẫu sẵn có [flows/rag-chatflow-ollama.json](flows/rag-chatflow-ollama.json) và [flows/rag-chatflow-openai.json](flows/rag-chatflow-openai.json) dựng sẵn luồng 3 node `Document Store (Vector) → Conversational Retrieval QA Chain` có bật `returnSourceDocuments: true`.
4. **Streaming SSE thật của Flowise v3.1:** Flowise đóng gói SSE theo định dạng `message:\ndata:{"event":"token"|"sourceDocuments"|"metadata"|"end"|"error","data":...}\n\n` — client trong `src/flowise_rag/client.py` xử lý token, `sourceDocuments` và metadata phiên, báo lỗi nếu stream bị hủy hoặc kết thúc sớm, và nhận cả phản hồi JSON thường mà Flowise gửi khi chatflow không hỗ trợ streaming.
5. **Quản lý bộ nhớ hội thoại qua `overrideConfig.sessionId`:** Giữ mạch chat nhiều lượt phía server và xem/xóa lịch sử phiên qua `/api/v1/chatmessage/{chatflowId}`.

---

## 2. Chạy thử ngay trong 5 giây (chế độ Offline — chưa cần bật Docker)

```bash
# 1. Cài .venv cực nhẹ (chỉ httpx + python-dotenv, ~30 MB)
make setup

# 2. Chạy trọn bộ 7 bước API (ping -> stores -> upsert -> chunks -> query -> SSE ask -> clear session)
make demo-offline
```

`make demo-offline` tự mở một server giả lập Flowise v3.1 ngay trên cổng loopback `127.0.0.1` tạm thời, chạy đủ 7 bước với 4 tài liệu trong `data/docs/` rồi tự tắt sạch.

---

## 3. Triển khai Flowise thật trên máy cá nhân (Docker Compose 1 container)

### Bước 1: Khởi động Flowise trên loopback `127.0.0.1:3000`
```bash
cp .env.example .env
make up
```
Container dùng image `3.1.3`, vì image `3.1.4` bị lỗi ngay khi khởi động. Nếu bạn đã có file `.env`, hãy đặt `FLOWISE_IMAGE_TAG=3.1.3` trong đó. Trên Linux, `make up` đổi chủ sở hữu của `./flowise-data` sang UID 1000 (user mà container sử dụng), nên có thể bạn cần `sudo` để sửa hoặc xóa thư mục này.

*(Hoặc nếu không dùng Docker, bạn có thể chạy trực tiếp bằng Node.js: `npx flowise start` — khi chạy native không qua Docker, dùng `http://127.0.0.1:11434` thay cho `http://host.docker.internal:11434` để gọi Ollama.)*

Mở trình duyệt tại **http://127.0.0.1:3000**, tạo tài khoản quản trị ban đầu, sau đó vào **Settings → API Keys** để tạo API key và dán vào `FLOWISE_API_KEY` trong `.env`.

### Bước 2: Tạo Document Store (FAISS lưu trong `./flowise-data`)
1. Vào mục **Document Stores → Add New**, đặt tên `Skyline Tech Handbook`.
2. Thêm **Document Loader → Text File**, tải 4 file trong `data/docs/` (`leave_policy.md`, `expense_guide.md`, `it_support.md`, `remote_work.md`), chọn **Recursive Character Text Splitter** (`chunkSize=500`, `chunkOverlap=80`).
3. Chọn **Embedding** & **Vector Store**:
   * *Chạy miễn phí bằng Ollama trên Mac:* chọn **Ollama Embeddings** với `Base URL = http://host.docker.internal:11434`, `Model = nomic-embed-text` *(nhớ bật `ollama serve` trên Mac trước)*.
   * *Chạy bằng OpenAI:* tạo Credential OpenAI trong Flowise UI, chọn **OpenAI Embeddings** (`text-embedding-3-small`).
   * Chọn **Vector Store → Faiss**, đặt `Base Path = /home/node/.flowise/faiss-skyline-ollama` *(hoặc `/home/node/.flowise/faiss-skyline-openai`)* rồi bấm **Upsert** (trạng thái store sẽ chuyển sang `UPSERTED`).
   * *(Nâng cấp production: khi cần đồng bộ tăng dần / xóa trùng tự động bằng Record Manager, bạn có thể trỏ sang cụm Qdrant hoặc Chroma riêng.)*
4. Copy **Document Store ID** dán vào `FLOWISE_STORE_ID` trong `.env`. Sau đó chạy `.venv/bin/python -m flowise_rag stores --store-id <store_id>` để lấy **Loader/Doc ID** dán vào `FLOWISE_DOC_ID` — bước này giúp lệnh `upsert` tái sử dụng đúng cấu hình Embeddings + FAISS bạn vừa tạo trên UI. Lệnh `upsert` bắt buộc có ID này: thiếu nó, Flowise không biết dùng vector store nào.

### Bước 3: Import Chatflow RAG sẵn có (1 click)
1. Vào **Chatflows → Add New → bánh răng (góc phải) → Load Chatflow**.
2. Chọn file:
   * `flows/rag-chatflow-ollama.json` *(3 node gọn: `Document Store (Vector)` + `ChatOllama` `qwen2.5:3b` qua `http://host.docker.internal:11434` → `Conversational Retrieval QA Chain`)*, hoặc
   * `flows/rag-chatflow-openai.json` *(3 node gọn: `Document Store (Vector)` + `ChatOpenAI` `gpt-4o-mini` → `Conversational Retrieval QA Chain`; chỉ cần chọn Credential OpenAI của bạn trên node `ChatOpenAI`)*.
3. Trên node **Document Store (Vector)** (`documentStoreVS`), chọn `Skyline Tech Handbook` (đã ở trạng thái `UPSERTED`), bấm **Save**, rồi copy **Chatflow ID** trên thanh URL dán vào `FLOWISE_CHATFLOW_ID` trong `.env`.

---

## 4. Năm bài thực hành qua CLI với Flowise thật

```bash
# Bài 1: Kiểm tra server & liệt kê Document Store / Chatflow
make ping
make stores
make chatflows

# Bài 2: Cập nhật tài liệu tự động bằng API (kèm metadata JSON; cần đặt FLOWISE_DOC_ID hoặc --doc-id)
.venv/bin/python -m flowise_rag upsert --metadata '{"dept":"hr-it","version":"2026"}'
# Mỗi lần upsert ghi lại toàn bộ index Faiss chỉ với chunk của loader đó, nên hãy upload tất cả file cùng lúc.
# `--no-replace` thêm một loader mới, nhưng Faiss khi đó chỉ tìm trong loader mới. Muốn nạp thêm dần, hãy dùng Qdrant hoặc Chroma.

# Bài 3: Soi từng chunk Flowise đã cắt (thay <loader_id> từ `stores --store-id ...`)
.venv/bin/python -m flowise_rag chunks --file-id <loader_id> --page 1

# Bài 4: Debug truy xuất vector thuần (không gọi LLM)
.venv/bin/python -m flowise_rag query "ngân sách học tập EXP-LEARN là bao nhiêu?"

# Bài 5: Hỏi đáp RAG có SSE streaming + sourceDocuments & quản lý lịch sử phiên
# Loader Text File của Flowise không lưu tên file, nên nguồn hiển thị là `blob`; hãy dựa vào đoạn trích để nhận biết.
.venv/bin/python -m flowise_rag ask "Nhân viên chính thức có bao nhiêu ngày phép năm?" --session-id s1 --stream
.venv/bin/python -m flowise_rag messages --session-id s1
.venv/bin/python -m flowise_rag clear-session --session-id s1
```

---

## 5. Kiểm thử & Lưu ý bảo mật

```bash
make test
```

* `docker-compose.yml` ghim phiên bản `flowiseai/flowise:3.1.3`, chạy bằng user không phải root (`UID 1000`) và **chỉ bind `127.0.0.1:3000:3000`**, không mở cổng ra mạng LAN.
* Không lưu API key trong `.env.example`, `docker-compose.yml` hay `flows/*.json`; `FlowiseAPIError` tự động che Bearer token (`[REDACTED]`).
* Upload multipart kiểm tra ranh giới thư mục (`Path.resolve().is_relative_to`), chống trùng symlink nội bộ, giới hạn kích thước file (10 MB) và không cho trộn `.pdf` với `.md`/`.txt` trong cùng một loader batch.

---

## 6. Tham chiếu chính thức từ Flowise

* **Mã nguồn chính thức Flowise:** [FlowiseAI/Flowise](https://github.com/FlowiseAI/Flowise)
* **Tài liệu chính thức Flowise (Document Stores & API):** [Flowise Docs](https://docs.flowiseai.com/)
* **Dự án tiếp theo trong lộ trình (#4/9):** [anythingllm-rag-example](https://github.com/AJackTi/anythingllm-rag-example) — Private RAG Workspace 1 container Docker & Developer REST API.

## Giấy phép

[MIT](LICENSE)
