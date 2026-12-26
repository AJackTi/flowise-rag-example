"""Typed Flowise v3.1.4 REST and SSE API client."""

from __future__ import annotations

import contextlib
import json
import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx

from flowise_rag.config import Settings
from flowise_rag.files import infer_loader_name, resolve_safe_file

_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)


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


class FlowiseClient:
    """Synchronous typed client for Flowise v3.1.4 REST & SSE APIs."""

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
            ) from exc
        self._raise_for_response(response, endpoint)
        return response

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
        data = self._request("GET", "/api/v1/document-store/store").json()
        if not isinstance(data, list):
            return []
        return [self._parse_store(item) for item in data if isinstance(item, dict)]

    def get_document_store(self, store_id: str) -> DocumentStoreSummary:
        """GET /api/v1/document-store/store/{storeId} — inspect one Document Store."""
        endpoint = f"/api/v1/document-store/store/{_enc(store_id)}"
        data = self._request("GET", endpoint).json()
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
        """POST /api/v1/document-store/upsert/{storeId} — safe multipart upload & upsert."""
        if not file_paths:
            raise ValueError("file_paths must contain at least one file.")
        if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                f"Invalid chunk settings: chunk_size={chunk_size}, chunk_overlap={chunk_overlap}."
            )

        allowed_base = base_dir if base_dir is not None else self.settings.docs_dir
        safe_paths = [
            resolve_safe_file(p, allowed_base, max_bytes=self.settings.max_upload_bytes)
            for p in file_paths
        ]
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
                mime, _ = mimetypes.guess_type(path.name)
                multipart_files.append(
                    ("files", (path.name, fh, mime or "application/octet-stream"))
                )
            payload = self._request(
                "POST", endpoint, data=form_data, files=multipart_files
            ).json()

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
        payload = self._request("POST", endpoint, json={}).json()
        payload_dict = payload if isinstance(payload, dict) else {}
        return UpsertResult(
            num_added=int(payload_dict.get("numAdded") or 0),
            num_updated=int(payload_dict.get("numUpdated") or 0),
            num_skipped=int(payload_dict.get("numSkipped") or 0),
            num_deleted=int(payload_dict.get("numDeleted") or 0),
            raw=payload_dict,
        )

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
        data = self._request("GET", endpoint).json()
        data_dict = data if isinstance(data, dict) else {}
        return ChunkPage(
            chunks=list(data_dict.get("chunks") or []),
            count=int(data_dict.get("count") or len(data_dict.get("chunks") or [])),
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
        data = self._request(
            "POST", "/api/v1/document-store/vectorstore/query", json=body
        ).json()
        data_dict = data if isinstance(data, dict) else {}
        return VectorQueryResult(
            time_taken_ms=int(data_dict.get("timeTaken") or 0),
            docs=list(data_dict.get("docs") or []),
        )

    def list_chatflows(self) -> list[ChatflowSummary]:
        """GET /api/v1/chatflows — list available Chatflows/Agentflows."""
        data = self._request("GET", "/api/v1/chatflows").json()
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
        data = self._request("POST", endpoint, json=body).json()
        data_dict = data if isinstance(data, dict) else {}
        return PredictionResult(
            text=str(data_dict.get("text") or ""),
            source_documents=_parse_source_docs(data_dict.get("sourceDocuments")),
            chat_id=data_dict.get("chatId"),
            session_id=data_dict.get("sessionId") or session_id,
        )

    def predict_stream(
        self,
        chatflow_id: str,
        question: str,
        session_id: str | None = None,
        override_config: dict[str, Any] | None = None,
        return_source_documents: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> PredictionResult:
        """POST /api/v1/prediction/{chatflowId} with streaming=true (Flowise SSE format)."""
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

        try:
            with self._client.stream(
                "POST", endpoint, headers=headers, json=body
            ) as response:
                if not response.is_success:
                    response.read()
                    self._raise_for_response(response, endpoint)

                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line or line == "message:" or line.startswith(":"):
                        if not line:
                            current_sse_event = None
                        continue
                    if line.startswith("event:"):
                        current_sse_event = line.split(":", 1)[1].strip()
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line.split(":", 1)[1].strip()
                    if not data_str or data_str == "[DONE]":
                        continue

                    event_name = current_sse_event or "token"
                    event_data: Any = data_str
                    try:
                        parsed = json.loads(data_str)
                        if isinstance(parsed, dict) and "event" in parsed:
                            event_name = str(parsed["event"])
                            event_data = parsed.get("data")
                        else:
                            event_data = parsed
                    except json.JSONDecodeError:
                        pass

                    if event_name == "token":
                        delta = str(event_data or "")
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
                    elif event_name == "error":
                        raise FlowiseAPIError(
                            status_code=response.status_code,
                            endpoint=endpoint,
                            detail=self._redact(str(event_data or "SSE stream error")),
                        )
        except httpx.HTTPError as exc:
            raise FlowiseAPIError(
                status_code=0,
                endpoint=endpoint,
                detail=self._redact(str(exc)),
            ) from exc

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
        endpoint = f"/api/v1/chatmessage/{_enc(chatflow_id)}"
        params = {"sessionId": session_id} if session_id else None
        data = self._request("GET", endpoint, params=params).json()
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
        endpoint = f"/api/v1/chatmessage/{_enc(chatflow_id)}"
        params = {"sessionId": session_id} if session_id else None
        self._request("DELETE", endpoint, params=params)
        return True
