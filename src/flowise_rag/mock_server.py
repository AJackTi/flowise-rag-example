"""Loopback-only (127.0.0.1) Flowise v3.1.4 HTTP+SSE simulator for offline demos & tests."""

from __future__ import annotations

import json
import re
import threading
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

_TOKEN_RE = re.compile(r"[\w]+(?:[.-][\w]+)*", re.UNICODE)
_MAX_REQUEST_BYTES = 15 * 1024 * 1024


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) >= 2}


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    """Parse multipart/form-data cleanly using Python 3.13 stdlib `email.parser`."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_policy).parsebytes(header_bytes + body)
    fields: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files.append((str(filename), payload))
        elif name:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return fields, files


class _MockFlowiseState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.store_id = "store-skyline-demo"
        self.loader_id = "loader-text-demo"
        self.chatflow_id = "chatflow-skyline-rag"
        self.chunks: list[dict[str, Any]] = []
        self.messages: dict[str, list[dict[str, Any]]] = {}

    def upsert(self, files: list[tuple[str, bytes]], metadata: dict[str, Any], replace: bool) -> dict[str, Any]:
        new_chunks: list[dict[str, Any]] = []
        chunk_no = 1 if replace else len(self.chunks) + 1
        for filename, raw in files:
            text = raw.decode("utf-8", errors="replace").strip()
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
            if not paragraphs and text:
                paragraphs = [text]
            for para in paragraphs:
                meta = {"source": filename, **metadata}
                new_chunks.append(
                    {
                        "id": f"chunk-{chunk_no}",
                        "chunkNo": chunk_no,
                        "pageContent": para,
                        "metadata": meta,
                    }
                )
                chunk_no += 1
        with self.lock:
            deleted = len(self.chunks) if replace else 0
            if replace:
                self.chunks = new_chunks
            else:
                self.chunks.extend(new_chunks)
        return {
            "numAdded": len(new_chunks),
            "numUpdated": 0,
            "numSkipped": 0,
            "numDeleted": deleted,
            "docId": self.loader_id,
        }

    def query(self, query_text: str, top_k: int = 4) -> list[dict[str, Any]]:
        q_toks = _tokens(query_text)
        with self.lock:
            snapshot = list(self.chunks)
        scored: list[tuple[int, int, dict[str, Any]]] = []
        for c in snapshot:
            overlap = len(q_toks & _tokens(c["pageContent"]))
            if overlap > 0:
                scored.append((overlap, -int(c["chunkNo"]), c))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [item[2] for item in scored[:top_k]]

    def record_turn(self, session_id: str, question: str, answer: str) -> None:
        with self.lock:
            history = self.messages.setdefault(session_id, [])
            history.append(
                {"id": f"msg-{uuid.uuid4().hex[:8]}", "role": "userMessage", "content": question}
            )
            history.append(
                {"id": f"msg-{uuid.uuid4().hex[:8]}", "role": "apiMessage", "content": answer}
            )


class MockFlowiseServer:
    """Context-managed loopback (`127.0.0.1`) mock server implementing Flowise v3.1.4 endpoints."""

    def __init__(self) -> None:
        self.host = "127.0.0.1"
        self.state = _MockFlowiseState()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    @property
    def default_store_id(self) -> str:
        return self.state.store_id

    @property
    def default_loader_id(self) -> str:
        return self.state.loader_id

    @property
    def default_chatflow_id(self) -> str:
        return self.state.chatflow_id

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        state = self.state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep CLI/test output clean

            def _read_body(self) -> bytes | None:
                raw_len = self.headers.get("Content-Length") or "0"
                try:
                    length = int(raw_len)
                except ValueError:
                    self._send_json(400, {"message": "Invalid Content-Length header"})
                    return None
                if length < 0:
                    self._send_json(400, {"message": "Negative Content-Length header"})
                    return None
                if length > _MAX_REQUEST_BYTES:
                    self._send_json(413, {"message": "Payload too large"})
                    return None
                return self.rfile.read(length) if length > 0 else b""

            def _send_json(self, code: int, payload: Any) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _send_text(self, code: int, text: str) -> None:
                raw = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                params = parse_qs(parsed.query)

                if path == "/api/v1/ping":
                    self._send_text(200, "pong")
                    return
                if path == "/api/v1/document-store/store":
                    with state.lock:
                        total_chunks = len(state.chunks)
                        total_chars = sum(len(c["pageContent"]) for c in state.chunks)
                    self._send_json(
                        200,
                        [
                            {
                                "id": state.store_id,
                                "name": "Skyline Tech Handbook (Offline Mock)",
                                "status": "SYNC",
                                "totalChunks": total_chunks,
                                "totalChars": total_chars,
                                "loaders": [{"id": state.loader_id, "loaderName": "Text File"}],
                            }
                        ],
                    )
                    return
                if path == f"/api/v1/document-store/store/{state.store_id}":
                    with state.lock:
                        total_chunks = len(state.chunks)
                        total_chars = sum(len(c["pageContent"]) for c in state.chunks)
                    self._send_json(
                        200,
                        {
                            "id": state.store_id,
                            "name": "Skyline Tech Handbook (Offline Mock)",
                            "status": "SYNC",
                            "totalChunks": total_chunks,
                            "totalChars": total_chars,
                            "loaders": [{"id": state.loader_id, "loaderName": "Text File"}],
                        },
                    )
                    return
                chunks_prefix = f"/api/v1/document-store/chunks/{state.store_id}/"
                if path.startswith(chunks_prefix):
                    parts = path[len(chunks_prefix):].split("/")
                    page_no = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 1
                    with state.lock:
                        page_size = 10
                        start = (page_no - 1) * page_size
                        # Mirror Flowise v3.1.4 TypeORM chunk response where metadata is a JSON string
                        slice_chunks = [
                            {
                                **c,
                                "metadata": json.dumps(c["metadata"], ensure_ascii=False),
                            }
                            for c in state.chunks[start : start + page_size]
                        ]
                        total = len(state.chunks)
                    self._send_json(
                        200,
                        {"chunks": slice_chunks, "count": total, "currentPage": page_no},
                    )
                    return
                if path == "/api/v1/chatflows":
                    self._send_json(
                        200,
                        [
                            {
                                "id": state.chatflow_id,
                                "name": "Skyline Tech RAG Chatflow (Offline Mock)",
                                "deployed": True,
                                "type": "CHATFLOW",
                            }
                        ],
                    )
                    return
                if path == f"/api/v1/chatmessage/{state.chatflow_id}":
                    sid = (params.get("sessionId") or [None])[0]
                    with state.lock:
                        if sid:
                            msgs = list(state.messages.get(sid, []))
                        else:
                            msgs = [m for session_msgs in state.messages.values() for m in session_msgs]
                    self._send_json(200, msgs)
                    return
                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

            def do_DELETE(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                params = parse_qs(parsed.query)
                if parsed.path == f"/api/v1/chatmessage/{state.chatflow_id}":
                    sid = (params.get("sessionId") or [None])[0]
                    with state.lock:
                        if sid:
                            removed = len(state.messages.pop(sid, []))
                        else:
                            removed = sum(len(v) for v in state.messages.values())
                            state.messages.clear()
                    self._send_json(200, {"deleted": removed})
                    return
                self._send_json(404, {"message": f"Unknown endpoint: {parsed.path}"})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = unquote(parsed.path)
                body = self._read_body()
                if body is None:
                    return

                if path == f"/api/v1/document-store/upsert/{state.store_id}":
                    ctype = self.headers.get("Content-Type", "")
                    fields, files = _parse_multipart(ctype, body)
                    meta: dict[str, Any] = {}
                    if fields.get("metadata"):
                        try:
                            meta = json.loads(fields["metadata"])
                        except json.JSONDecodeError:
                            self._send_json(400, {"message": "Invalid metadata JSON"})
                            return
                    replace = fields.get("replaceExisting", "true").lower() != "false"
                    result = state.upsert(files, meta, replace=replace)
                    self._send_json(200, result)
                    return

                if path == f"/api/v1/document-store/refresh/{state.store_id}":
                    with state.lock:
                        count = len(state.chunks)
                    self._send_json(
                        200,
                        [{"numAdded": 0, "numUpdated": count, "numSkipped": 0, "numDeleted": 0}],
                    )
                    return

                if path == "/api/v1/document-store/vectorstore/query":
                    req = json.loads(body.decode("utf-8") or "{}")
                    if req.get("storeId") != state.store_id:
                        self._send_json(404, {"message": "Document store not found"})
                        return
                    docs = state.query(str(req.get("query") or ""), top_k=4)
                    self._send_json(200, {"timeTaken": 7, "docs": docs})
                    return

                if path == f"/api/v1/prediction/{state.chatflow_id}":
                    req = json.loads(body.decode("utf-8") or "{}")
                    question = str(req.get("question") or "").strip()
                    override = req.get("overrideConfig") or {}
                    session_id = str(override.get("sessionId") or "default")
                    streaming = bool(req.get("streaming", False))
                    docs = state.query(question, top_k=3)
                    if docs:
                        answer = (
                            "Theo sổ tay Skyline Tech (offline mock): "
                            + " ".join(d["pageContent"].replace("\n", " ") for d in docs[:2])
                        )
                    else:
                        answer = "Không tìm thấy thông tin phù hợp trong sổ tay nội bộ Skyline Tech."
                    state.record_turn(session_id, question, answer)
                    source_docs = [
                        {"pageContent": d["pageContent"], "metadata": d["metadata"]}
                        for d in docs
                    ]
                    chat_id = f"chat-{uuid.uuid4().hex[:8]}"

                    if not streaming:
                        self._send_json(
                            200,
                            {
                                "text": answer,
                                "chatId": chat_id,
                                "sessionId": session_id,
                                "sourceDocuments": source_docs,
                            },
                        )
                        return

                    # Authentic Flowise v3.1.4 SSE framing (`message:\ndata:{...}\n\n`)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    words = answer.split(" ")
                    for idx, word in enumerate(words):
                        piece = word if idx == len(words) - 1 else word + " "
                        frame = (
                            "message:\ndata:"
                            + json.dumps({"event": "token", "data": piece}, ensure_ascii=False)
                            + "\n\n"
                        )
                        self.wfile.write(frame.encode("utf-8"))
                    for evt in (
                        {"event": "sourceDocuments", "data": source_docs},
                        {"event": "metadata", "data": {"chatId": chat_id, "sessionId": session_id}},
                        {"event": "end", "data": "[DONE]"},
                    ):
                        self.wfile.write(
                            ("message:\ndata:" + json.dumps(evt, ensure_ascii=False) + "\n\n").encode(
                                "utf-8"
                            )
                        )
                    self.wfile.flush()
                    return

                self._send_json(404, {"message": f"Unknown endpoint: {path}"})

        return Handler

    def start(self) -> None:
        self._httpd = ThreadingHTTPServer((self.host, 0), self._make_handler())
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> MockFlowiseServer:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
