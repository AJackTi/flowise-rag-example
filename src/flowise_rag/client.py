"""Typed Flowise v3.1 REST and SSE API client."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import mimetypes
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from flowise_rag.config import Settings
from flowise_rag.files import infer_loader_name, resolve_safe_file

_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_SSE_EOL_RE = re.compile(r"\r\n|\n|\r")
_MIME_TYPES = {
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
}


class FlowiseAPIError(RuntimeError):
    """Raised when Flowise returns an HTTP/SSE error or connection fails."""

    def __init__(self, status_code: int, endpoint: str, detail: str) -> None:
        self.status_code = status_code
        self.endpoint = endpoint
        self.detail = detail
        super().__init__(f"Flowise API error ({status_code}) on {endpoint}: {detail}")


@dataclass(frozen=True)
class DocumentStoreSummary:
    id: str
    name: str
    status: str
    total_chunks: int
    total_chars: int
    loaders: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class UpsertResult:
    num_added: int
    num_updated: int
    num_skipped: int
    num_deleted: int
    doc_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkPage:
    chunks: list[dict[str, Any]]
    count: int
    current_page: int


@dataclass(frozen=True)
class VectorQueryResult:
    time_taken_ms: int
    docs: list[dict[str, Any]]


@dataclass(frozen=True)
class ChatflowSummary:
    id: str
    name: str
    deployed: bool
    flow_type: str


@dataclass(frozen=True)
class SourceDocument:
    page_content: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class PredictionResult:
    text: str
    source_documents: list[SourceDocument] = field(default_factory=list)
    chat_id: str | None = None
    session_id: str | None = None


@dataclass(frozen=True)
class StreamEvent:
    event: str
    data: Any


@dataclass(frozen=True)
class ChatMessage:
    id: str
    role: str
    content: str
    created_date: str | None = None


def _enc(segment: str) -> str:
    cleaned = segment.strip()
    if not cleaned:
        raise ValueError("Required Flowise resource ID must not be empty.")
    return quote(cleaned, safe="")


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _parse_source_docs(raw: Any) -> list[SourceDocument]:
    if not isinstance(raw, list):
        return []
    docs: list[SourceDocument] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        docs.append(
            SourceDocument(
                page_content=str(item.get("pageContent") or ""),
                metadata=dict(item.get("metadata") or {}),
            )
        )
    return docs


def _parse_prediction(data: Any, session_id: str | None) -> PredictionResult:
    data_dict = data if isinstance(data, dict) else {}
    return PredictionResult(
        text=str(data_dict.get("text") or ""),
        source_documents=_parse_source_docs(data_dict.get("sourceDocuments")),
        chat_id=data_dict.get("chatId"),
        session_id=data_dict.get("sessionId") or session_id,
    )


def _iter_sse_lines(response: httpx.Response) -> Iterator[str]:
    """Yield lines split only on CRLF, LF or CR, as SSE requires.

    `httpx.Response.iter_lines` also splits on characters such as U+2028, which may
    appear unescaped inside a JSON string.
    """
    buffer = ""
    for text in response.iter_text():
        buffer += text
        # A trailing CR may be the first half of a CRLF, so keep it for the next chunk.
        end = len(buffer) - buffer.endswith("\r")
        *lines, rest = _SSE_EOL_RE.split(buffer[:end])
        buffer = rest + buffer[end:]
        yield from lines
    if buffer:
        yield from _SSE_EOL_RE.split(buffer)


class FlowiseClient:
    """Synchronous typed client for Flowise v3.1 REST & SSE APIs."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=settings.base_url,
                timeout=httpx.Timeout(settings.timeout_seconds),
                # A local server is never behind a proxy, so keep the API key out of HTTP_PROXY.
                trust_env=not is_loopback(httpx.URL(settings.base_url).host),
            )
        )

    def __enter__(self) -> FlowiseClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _redact(self, text: str) -> str:
        sanitized = _BEARER_RE.sub("Bearer [REDACTED]", text)
        if self.settings.api_key:
            sanitized = sanitized.replace(self.settings.api_key, "[REDACTED]")
        return sanitized

    def _raise_for_response(self, response: httpx.Response, endpoint: str) -> None:
        if response.is_success:
            return
        detail = response.text.strip()
        try:
            payload = response.json()
            if isinstance(payload, dict) and payload.get("message"):
                detail = str(payload["message"])
        except ValueError:
            pass
        raise FlowiseAPIError(
            status_code=response.status_code,
            endpoint=endpoint,
            detail=self._redact(detail or response.reason_phrase or "HTTP error"),
        )

    def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> httpx.Response:
        headers = self._headers()
        extra_headers = kwargs.pop("headers", None)
        if extra_headers:
            headers.update(extra_headers)
        try:
            response = self._client.request(method, endpoint, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise FlowiseAPIError(
                status_code=0,
                endpoint=endpoint,
                detail=self._redact(str(exc)),
            ) from None
        self._raise_for_response(response, endpoint)
        return response

    def _parse_json(self, response: httpx.Response, endpoint: str) -> Any:
        try:
            return response.json()
        except ValueError:
            raise FlowiseAPIError(
                status_code=response.status_code,
                endpoint=endpoint,
                detail="Expected JSON response body from Flowise API.",
            ) from None

    def _request_json(self, method: str, endpoint: str, **kwargs: Any) -> Any:
        return self._parse_json(self._request(method, endpoint, **kwargs), endpoint)

    def ping(self) -> str:
        """GET /api/v1/ping — verify Flowise server is reachable."""
        resp = self._request("GET", "/api/v1/ping")
        return resp.text.strip()

    @staticmethod
    def _parse_store(item: dict[str, Any]) -> DocumentStoreSummary:
        return DocumentStoreSummary(
            id=str(item.get("id", "")),
            name=str(item.get("name", "")),
            status=str(item.get("status", "UNKNOWN")),
            total_chunks=int(item.get("totalChunks") or 0),
            total_chars=int(item.get("totalChars") or 0),
            loaders=list(item.get("loaders") or []),
        )

    def list_document_stores(self) -> list[DocumentStoreSummary]:
        """GET /api/v1/document-store/store — list all Document Stores."""
        data = self._request_json("GET", "/api/v1/document-store/store")
        if not isinstance(data, list):
            return []
        return [self._parse_store(item) for item in data if isinstance(item, dict)]

    def get_document_store(self, store_id: str) -> DocumentStoreSummary:
        """GET /api/v1/document-store/store/{storeId} — inspect one Document Store."""
        endpoint = f"/api/v1/document-store/store/{_enc(store_id)}"
        data = self._request_json("GET", endpoint)
        return self._parse_store(data if isinstance(data, dict) else {})

    def upsert_document_files(
        self,
        store_id: str,
        file_paths: list[Path],
        base_dir: Path | None = None,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        replace_existing: bool = True,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> UpsertResult:
        """POST /api/v1/document-store/upsert/{storeId} — safe multipart upload & upsert.

        Pass the `doc_id` of a loader in a store configured in the Flowise UI: Flowise reads
        the Embeddings and Vector Store settings through it and rejects the call without it.
        With `replace_existing=False` the files become a new loader. A Faiss index is
        rewritten by each upsert, so afterwards it holds only that loader's chunks.
        """
        if not file_paths:
            raise ValueError("file_paths must contain at least one file.")
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                f"Invalid chunk settings: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}."
            )

        allowed_base = base_dir if base_dir is not None else self.settings.docs_dir
        safe_paths = list(
            dict.fromkeys(
                resolve_safe_file(p, allowed_base, max_bytes=self.settings.max_upload_bytes)
                for p in file_paths
            )
        )
        loader_name = infer_loader_name(safe_paths)

        form_data: dict[str, str] = {
            "replaceExisting": "true" if replace_existing else "false",
            "loader": json.dumps({"name": loader_name, "config": {}}),
            "splitter": json.dumps(
                {
                    "name": "recursiveCharacterTextSplitter",
                    "config": {
                        "chunkSize": chunk_size,
                        "chunkOverlap": chunk_overlap,
                    },
                }
            ),
        }
        if doc_id:
            form_data["docId"] = doc_id.strip()
        if metadata is not None:
            form_data["metadata"] = json.dumps(metadata, ensure_ascii=False)

        endpoint = f"/api/v1/document-store/upsert/{_enc(store_id)}"
        with contextlib.ExitStack() as stack:
            multipart_files = []
            for path in safe_paths:
                fh = stack.enter_context(path.open("rb"))
                mime = (
                    _MIME_TYPES.get(path.suffix.lower())
                    or mimetypes.guess_type(path.name)[0]
                )
                multipart_files.append(
                    ("files", (path.name, fh, mime or "application/octet-stream"))
                )
            payload = self._request_json(
                "POST", endpoint, data=form_data, files=multipart_files
            )

        payload_dict = payload if isinstance(payload, dict) else {}
        return UpsertResult(
            num_added=int(payload_dict.get("numAdded") or 0),
            num_updated=int(payload_dict.get("numUpdated") or 0),
            num_skipped=int(payload_dict.get("numSkipped") or 0),
            num_deleted=int(payload_dict.get("numDeleted") or 0),
            doc_id=(
                str(payload_dict["docId"])
                if payload_dict.get("docId") is not None
                else doc_id
            ),
            raw=payload_dict,
        )

    def refresh_document_store(self, store_id: str) -> UpsertResult:
        """POST /api/v1/document-store/refresh/{storeId} — re-sync an existing Document Store."""
        endpoint = f"/api/v1/document-store/refresh/{_enc(store_id)}"
        payload = self._request_json("POST", endpoint, json={})
        if isinstance(payload, list):
            items = [item for item in payload if isinstance(item, dict)]
            return UpsertResult(
                num_added=sum(int(i.get("numAdded") or 0) for i in items),
                num_updated=sum(int(i.get("numUpdated") or 0) for i in items),
                num_skipped=sum(int(i.get("numSkipped") or 0) for i in items),
                num_deleted=sum(int(i.get("numDeleted") or 0) for i in items),
                raw={"items": items},
            )
        payload_dict = payload if isinstance(payload, dict) else {}
        return UpsertResult(
            num_added=int(payload_dict.get("numAdded") or 0),
            num_updated=int(payload_dict.get("numUpdated") or 0),
            num_skipped=int(payload_dict.get("numSkipped") or 0),
            num_deleted=int(payload_dict.get("numDeleted") or 0),
            raw=payload_dict,
        )

    @staticmethod
    def _normalize_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
        normalized = dict(chunk)
        meta = normalized.get("metadata")
        if isinstance(meta, str):
            try:
                parsed = json.loads(meta)
                normalized["metadata"] = parsed if isinstance(parsed, dict) else {}
            except ValueError:
                normalized["metadata"] = {}
        elif not isinstance(meta, dict):
            normalized["metadata"] = {}
        return normalized

    def list_chunks(
        self,
        store_id: str,
        file_id: str,
        page_no: int = 1,
    ) -> ChunkPage:
        """GET /api/v1/document-store/chunks/{storeId}/{fileId}/{pageNo}."""
        if page_no <= 0:
            raise ValueError("page_no must be >= 1")
        endpoint = (
            f"/api/v1/document-store/chunks/{_enc(store_id)}/{_enc(file_id)}/{page_no}"
        )
        data = self._request_json("GET", endpoint)
        data_dict = data if isinstance(data, dict) else {}
        raw_chunks = data_dict.get("chunks") or []
        chunks = [
            self._normalize_chunk(c) for c in raw_chunks if isinstance(c, dict)
        ]
        return ChunkPage(
            chunks=chunks,
            count=int(data_dict.get("count") or len(chunks)),
            current_page=int(data_dict.get("currentPage") or page_no),
        )

    def query_vector_store(
        self,
        store_id: str,
        query: str,
        inputs: dict[str, Any] | None = None,
    ) -> VectorQueryResult:
        """POST /api/v1/document-store/vectorstore/query — debug raw retrieval."""
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        body: dict[str, Any] = {"storeId": store_id.strip(), "query": query.strip()}
        if inputs:
            body["inputs"] = inputs
        data = self._request_json(
            "POST", "/api/v1/document-store/vectorstore/query", json=body
        )
        data_dict = data if isinstance(data, dict) else {}
        return VectorQueryResult(
            time_taken_ms=int(data_dict.get("timeTaken") or 0),
            docs=list(data_dict.get("docs") or []),
        )

    def list_chatflows(self) -> list[ChatflowSummary]:
        """GET /api/v1/chatflows — list available Chatflows/Agentflows."""
        data = self._request_json("GET", "/api/v1/chatflows")
        if not isinstance(data, list):
            return []
        return [
            ChatflowSummary(
                id=str(item.get("id", "")),
                name=str(item.get("name", "")),
                deployed=bool(item.get("deployed", False)),
                flow_type=str(item.get("type", "CHATFLOW")),
            )
            for item in data
            if isinstance(item, dict)
        ]

    @staticmethod
    def _prediction_body(
        question: str,
        session_id: str | None,
        override_config: dict[str, Any] | None,
        return_source_documents: bool,
        streaming: bool,
    ) -> dict[str, Any]:
        if not question or not question.strip():
            raise ValueError("Question must not be empty.")
        override = dict(override_config or {})
        if session_id:
            override["sessionId"] = session_id
        if return_source_documents:
            override.setdefault("returnSourceDocuments", True)
        body: dict[str, Any] = {
            "question": question.strip(),
            "streaming": streaming,
        }
        if override:
            body["overrideConfig"] = override
        return body

    def predict(
        self,
        chatflow_id: str,
        question: str,
        session_id: str | None = None,
        override_config: dict[str, Any] | None = None,
        return_source_documents: bool = True,
    ) -> PredictionResult:
        """POST /api/v1/prediction/{chatflowId} — non-streaming RAG prediction."""
        endpoint = f"/api/v1/prediction/{_enc(chatflow_id)}"
        body = self._prediction_body(
            question, session_id, override_config, return_source_documents, streaming=False
        )
        data = self._request_json("POST", endpoint, json=body)
        return _parse_prediction(data, session_id)

    def predict_stream(
        self,
        chatflow_id: str,
        question: str,
        session_id: str | None = None,
        override_config: dict[str, Any] | None = None,
        return_source_documents: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> PredictionResult:
        """POST /api/v1/prediction/{chatflowId} with streaming=true (Flowise SSE format).

        Flowise answers with plain JSON when the chatflow cannot stream (for example when
        post-processing is enabled); `on_token` then receives the whole answer at once.
        """
        endpoint = f"/api/v1/prediction/{_enc(chatflow_id)}"
        body = self._prediction_body(
            question, session_id, override_config, return_source_documents, streaming=True
        )
        headers = self._headers()
        headers["Accept"] = "text/event-stream"

        tokens: list[str] = []
        source_docs: list[SourceDocument] = []
        chat_id: str | None = None
        final_session_id: str | None = session_id
        current_sse_event: str | None = None
        data_lines: list[str] = []
        saw_end = False

        def _dispatch(status_code: int) -> None:
            nonlocal source_docs, chat_id, final_session_id, current_sse_event, saw_end
            if not data_lines:
                current_sse_event = None
                return
            data_str = "\n".join(data_lines)
            data_lines.clear()
            event_name = current_sse_event or "token"
            current_sse_event = None

            if data_str == "":
                return
            if data_str == "[DONE]" and event_name != "abort":
                saw_end = True
                return

            event_data: Any = data_str
            stripped = data_str.lstrip()
            if stripped.startswith("{") or (
                event_name in {"sourceDocuments", "metadata"}
                and stripped.startswith("[")
            ):
                try:
                    parsed = json.loads(data_str)
                except json.JSONDecodeError:
                    raise FlowiseAPIError(
                        status_code=status_code,
                        endpoint=endpoint,
                        detail=self._redact(
                            f"Malformed SSE JSON frame: {data_str[:120]}"
                        ),
                    ) from None
                if isinstance(parsed, dict) and "event" in parsed:
                    event_name = str(parsed["event"])
                    event_data = parsed.get("data")
                elif event_name in {"sourceDocuments", "metadata"}:
                    event_data = parsed

            if event_name == "token":
                if event_data is not None:
                    delta = str(event_data)
                    if delta:
                        tokens.append(delta)
                        if on_token is not None:
                            on_token(delta)
            elif event_name == "sourceDocuments":
                source_docs = _parse_source_docs(event_data)
            elif event_name == "metadata" and isinstance(event_data, dict):
                if event_data.get("chatId"):
                    chat_id = str(event_data["chatId"])
                if event_data.get("sessionId"):
                    final_session_id = str(event_data["sessionId"])
            elif event_name == "end":
                saw_end = True
            elif event_name == "abort":
                raise FlowiseAPIError(
                    status_code=status_code,
                    endpoint=endpoint,
                    detail="SSE stream aborted by Flowise.",
                )
            elif event_name == "error":
                raise FlowiseAPIError(
                    status_code=status_code,
                    endpoint=endpoint,
                    detail=self._redact(str(event_data or "SSE stream error")),
                )

        try:
            with self._client.stream(
                "POST", endpoint, headers=headers, json=body
            ) as response:
                if not response.is_success:
                    response.read()
                    self._raise_for_response(response, endpoint)

                ctype = response.headers.get("content-type", "").lower()
                if "application/json" in ctype:
                    response.read()
                    result = _parse_prediction(self._parse_json(response, endpoint), session_id)
                    if result.text and on_token is not None:
                        on_token(result.text)
                    return result
                if "text/event-stream" not in ctype:
                    raise FlowiseAPIError(
                        status_code=response.status_code,
                        endpoint=endpoint,
                        detail=f"Expected text/event-stream SSE response, got {ctype or 'unknown'}.",
                    )

                for raw_line in _iter_sse_lines(response):
                    if raw_line == "":
                        _dispatch(response.status_code)
                        continue
                    if raw_line.startswith(":") or raw_line.strip() == "message:":
                        continue
                    if raw_line.startswith("event:"):
                        val = raw_line[6:]
                        if val.startswith(" "):
                            val = val[1:]
                        current_sse_event = val.strip()
                        continue
                    if raw_line.startswith("data:"):
                        val = raw_line[5:]
                        if val.startswith(" "):
                            val = val[1:]
                        data_lines.append(val)

                _dispatch(response.status_code)
                if not saw_end:
                    raise FlowiseAPIError(
                        status_code=response.status_code,
                        endpoint=endpoint,
                        detail="Incomplete SSE stream: ended before the end event.",
                    )
        except httpx.HTTPError as exc:
            raise FlowiseAPIError(
                status_code=0,
                endpoint=endpoint,
                detail=self._redact(str(exc)),
            ) from None

        return PredictionResult(
            text="".join(tokens),
            source_documents=source_docs,
            chat_id=chat_id,
            session_id=final_session_id,
        )

    def get_chat_messages(
        self,
        chatflow_id: str,
        session_id: str | None = None,
    ) -> list[ChatMessage]:
        """GET /api/v1/chatmessage/{chatflowId} — retrieve session history."""
        if session_id is not None and not session_id.strip():
            raise ValueError("session_id must not be empty when provided.")
        endpoint = f"/api/v1/chatmessage/{_enc(chatflow_id)}"
        params = {"sessionId": session_id.strip()} if session_id is not None else None
        data = self._request_json("GET", endpoint, params=params)
        if not isinstance(data, list):
            return []
        return [
            ChatMessage(
                id=str(item.get("id", "")),
                role=str(item.get("role", "")),
                content=str(item.get("content", "")),
                created_date=item.get("createdDate"),
            )
            for item in data
            if isinstance(item, dict)
        ]

    def delete_chat_messages(
        self,
        chatflow_id: str,
        session_id: str | None = None,
    ) -> bool:
        """DELETE /api/v1/chatmessage/{chatflowId} — clear session messages."""
        if session_id is not None and not session_id.strip():
            raise ValueError("session_id must not be empty when provided.")
        endpoint = f"/api/v1/chatmessage/{_enc(chatflow_id)}"
        params = {"sessionId": session_id.strip()} if session_id is not None else None
        self._request("DELETE", endpoint, params=params)
        return True
