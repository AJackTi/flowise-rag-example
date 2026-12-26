import json
from pathlib import Path

import httpx
import pytest

from flowise_rag.client import FlowiseAPIError, FlowiseClient
from flowise_rag.config import Settings


def _make_client(handler, api_key: str | None = "secret-bearer-token-123"):
    settings = Settings(
        base_url="http://127.0.0.1:3000",
        api_key=api_key,
        store_id="store-1",
        chatflow_id="flow-1",
    )
    http_client = httpx.Client(
        base_url=settings.base_url,
        transport=httpx.MockTransport(handler),
    )
    return FlowiseClient(settings, http_client=http_client)


def test_ping_stores_chatflows_refresh_chunks_and_vector_query():
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        path = request.url.path
        if path == "/api/v1/ping":
            return httpx.Response(200, text="pong")
        if path == "/api/v1/document-store/store" and request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "store-1",
                        "name": "Skyline Handbook",
                        "status": "SYNC",
                        "totalChunks": 12,
                        "totalChars": 4800,
                        "loaders": [{"id": "loader-1", "loaderName": "Text File"}],
                    }
                ],
            )
        if path == "/api/v1/document-store/store/store-1":
            return httpx.Response(
                200,
                json={
                    "id": "store-1",
                    "name": "Skyline Handbook",
                    "status": "SYNC",
                    "totalChunks": 12,
                    "totalChars": 4800,
                    "loaders": [{"id": "loader-1", "loaderName": "Text File"}],
                },
            )
        if path == "/api/v1/document-store/refresh/store-1" and request.method == "POST":
            return httpx.Response(
                200,
                json=[
                    {"numAdded": 3, "numUpdated": 2, "numSkipped": 4, "numDeleted": 0},
                    {"numAdded": 1, "numUpdated": 0, "numSkipped": 2, "numDeleted": 1},
                ],
            )
        if path == "/api/v1/document-store/chunks/store-1/loader-1/1":
            # Flowise v3.1 returns TypeORM `metadata` column as a JSON string
            return httpx.Response(
                200,
                json={
                    "chunks": [
                        {
                            "id": "c1",
                            "chunkNo": 1,
                            "pageContent": "15 ngày nghỉ phép",
                            "metadata": '{"source":"leave_policy.md"}',
                        }
                    ],
                    "count": 1,
                    "currentPage": 1,
                },
            )
        if path == "/api/v1/document-store/vectorstore/query" and request.method == "POST":
            body = json.loads(request.content.decode())
            assert body["storeId"] == "store-1"
            assert body["query"] == "nghỉ phép"
            return httpx.Response(
                200,
                json={
                    "timeTaken": 18,
                    "docs": [
                        {"id": "c1", "chunkNo": 1, "pageContent": "15 ngày nghỉ phép năm", "metadata": {"source": "leave_policy.md"}}
                    ],
                },
            )
        if path == "/api/v1/chatflows":
            return httpx.Response(
                200,
                json=[{"id": "flow-1", "name": "Skyline RAG", "deployed": True, "type": "CHATFLOW"}],
            )
        return httpx.Response(404, json={"message": "not found"})

    with _make_client(handler) as client:
        assert client.ping() == "pong"
        stores = client.list_document_stores()
        assert len(stores) == 1 and stores[0].total_chunks == 12
        detail = client.get_document_store("store-1")
        assert detail.loaders[0]["id"] == "loader-1"
        ref = client.refresh_document_store("store-1")
        assert ref.num_added == 4 and ref.num_updated == 2 and ref.num_deleted == 1
        page = client.list_chunks("store-1", "loader-1", page_no=1)
        assert page.count == 1 and "15 ngày" in page.chunks[0]["pageContent"]
        assert isinstance(page.chunks[0]["metadata"], dict)
        assert page.chunks[0]["metadata"]["source"] == "leave_policy.md"
        vq = client.query_vector_store("store-1", "nghỉ phép")
        assert vq.time_taken_ms == 18 and len(vq.docs) == 1
        flows = client.list_chatflows()
        assert flows[0].id == "flow-1"

    assert all(h == "Bearer secret-bearer-token-123" for h in seen_auth)


def test_upsert_document_files_sends_multipart_and_json_fields(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    f1 = docs / "leave_policy.md"
    f1.write_text("# Leave\n15 ngay phep.\n", encoding="utf-8")

    captured_body = b""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        assert request.url.path == "/api/v1/document-store/upsert/store-1"
        assert "multipart/form-data" in request.headers.get("content-type", "")
        captured_body = request.content
        return httpx.Response(
            200,
            json={"numAdded": 2, "numUpdated": 0, "numSkipped": 0, "numDeleted": 0, "docId": "loader-1"},
        )

    with _make_client(handler) as client:
        res = client.upsert_document_files(
            store_id="store-1",
            file_paths=[f1],
            base_dir=docs,
            doc_id="loader-1",
            metadata={"env": "lab"},
            replace_existing=True,
            chunk_size=500,
            chunk_overlap=80,
        )
    assert res.num_added == 2
    assert res.doc_id == "loader-1"
    decoded = captured_body.decode("utf-8", errors="ignore")
    assert 'name="files"' in decoded
    assert "leave_policy.md" in decoded
    assert "recursiveCharacterTextSplitter" in decoded
    assert '"env": "lab"' in decoded


def test_predict_json_streaming_sse_and_chat_messages():
    sse_payload = (
        "message:\n"
        'data:{"event":"token","data":"Nhân viên được "}\n\n'
        "message:\n"
        'data:{"event":"token","data":"15 ngày phép."}\n\n'
        "message:\n"
        'data:{"event":"sourceDocuments","data":[{"pageContent":"15 ngày phép năm","metadata":{"source":"leave_policy.md"}}]}\n\n'
        "message:\n"
        'data:{"event":"metadata","data":{"chatId":"chat-9","sessionId":"sess-1"}}\n\n'
        "message:\n"
        'data:{"event":"end","data":"[DONE]"}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/prediction/flow-1":
            body = json.loads(request.content.decode())
            if body.get("streaming"):
                return httpx.Response(
                    200,
                    text=sse_payload,
                    headers={"content-type": "text/event-stream"},
                )
            return httpx.Response(
                200,
                json={
                    "text": "15 ngày phép năm.",
                    "chatId": "chat-1",
                    "sessionId": "sess-1",
                    "sourceDocuments": [
                        {"pageContent": "15 ngày nghỉ phép", "metadata": {"source": "leave_policy.md"}}
                    ],
                },
            )
        if request.url.path == "/api/v1/chatmessage/flow-1" and request.method == "GET":
            assert request.url.params.get("sessionId") == "sess-1"
            return httpx.Response(
                200,
                json=[
                    {"id": "m1", "role": "userMessage", "content": "Nghỉ phép?"},
                    {"id": "m2", "role": "apiMessage", "content": "15 ngày."},
                ],
            )
        if request.url.path == "/api/v1/chatmessage/flow-1" and request.method == "DELETE":
            return httpx.Response(200, json={"deleted": 2})
        return httpx.Response(404)

    with _make_client(handler) as client:
        pred = client.predict("flow-1", "Nghỉ phép bao nhiêu ngày?", session_id="sess-1")
        assert pred.text == "15 ngày phép năm."
        assert len(pred.source_documents) == 1
        assert pred.source_documents[0].metadata["source"] == "leave_policy.md"

        tokens: list[str] = []
        stream_pred = client.predict_stream(
            "flow-1",
            "Nghỉ phép bao nhiêu ngày?",
            session_id="sess-1",
            on_token=tokens.append,
        )
        assert "".join(tokens) == "Nhân viên được 15 ngày phép."
        assert stream_pred.text == "Nhân viên được 15 ngày phép."
        assert stream_pred.chat_id == "chat-9"
        assert len(stream_pred.source_documents) == 1

        msgs = client.get_chat_messages("flow-1", session_id="sess-1")
        assert len(msgs) == 2 and msgs[0].role == "userMessage"
        deleted = client.delete_chat_messages("flow-1", session_id="sess-1")
        assert deleted is True


def test_errors_never_leak_bearer_token_and_sse_error_event_raises():
    secret = "super-secret-flowise-token-999"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/ping":
            return httpx.Response(
                401,
                json={"message": f"Unauthorized for Bearer {secret}"},
            )
        if request.url.path == "/api/v1/prediction/flow-1":
            return httpx.Response(
                200,
                text='message:\ndata:{"event":"error","data":"Model key invalid"}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(500, text="Internal error")

    with _make_client(handler, api_key=secret) as client:
        with pytest.raises(FlowiseAPIError) as exc_info:
            client.ping()
        assert exc_info.value.status_code == 401
        assert secret not in str(exc_info.value)

        with pytest.raises(FlowiseAPIError, match="Model key invalid"):
            client.predict_stream("flow-1", "test")


def test_upsert_deduplicates_symlink_and_uses_deterministic_markdown_mime(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    f1 = docs / "leave_policy.md"
    f1.write_text("# Leave\n15 ngay phep.\n", encoding="utf-8")
    alias = docs / "alias.md"
    alias.symlink_to(f1)

    captured = b""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured
        captured = request.content
        return httpx.Response(200, json={"numAdded": 1, "numUpdated": 0, "numSkipped": 0, "numDeleted": 0})

    with _make_client(handler) as client:
        client.upsert_document_files("store-1", [f1, alias], base_dir=docs)

    decoded = captured.decode("utf-8", errors="ignore")
    assert decoded.count('name="files"') == 1
    assert "Content-Type: text/markdown" in decoded


def test_sse_edge_cases_multiline_falsy_truncated_and_blank_session_rejected():
    standard_sse = (
        ": keep-alive\n\n"
        "event: token\n"
        "data: line1\n"
        "data: line2\n\n"
        "event: token\n"
        "data:  0\n\n"
        "event: end\n"
        "data: [DONE]\n\n"
    )
    truncated_json_sse = 'message:\ndata:{"event":"token","data":"hel\n\n'

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if body["question"] == "truncated":
            return httpx.Response(200, text=truncated_json_sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, text=standard_sse, headers={"content-type": "text/event-stream"})

    with _make_client(handler) as client:
        res = client.predict_stream("flow-1", "multiline")
        assert res.text == "line1\nline2 0"

        with pytest.raises(FlowiseAPIError, match="SSE"):
            client.predict_stream("flow-1", "truncated")

        with pytest.raises(ValueError, match="session_id"):
            client.delete_chat_messages("flow-1", session_id="   ")


def _sse(*events: tuple[str, object]) -> str:
    return "".join(
        "message:\ndata:" + json.dumps({"event": e, "data": d}, ensure_ascii=False) + "\n\n" for e, d in events
    )


def test_stream_accepts_json_fallback_and_rejects_html():
    replies = {
        "json": httpx.Response(200, json={"text": "15 days", "chatId": "c1", "sourceDocuments": [{"pageContent": "p"}]}),
        "html": httpx.Response(200, html="<html>Login</html>"),
        "badjson": httpx.Response(200, text="{", headers={"content-type": "application/json"}),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return replies[json.loads(request.content)["question"]]

    with _make_client(handler) as client:
        shown: list[str] = []
        result = client.predict_stream("flow-1", "json", session_id="s1", on_token=shown.append)
        assert (result.text, shown, result.chat_id, result.session_id) == ("15 days", ["15 days"], "c1", "s1")
        assert result.source_documents[0].page_content == "p"
        with pytest.raises(FlowiseAPIError, match="event-stream"):
            client.predict_stream("flow-1", "html")
        with pytest.raises(FlowiseAPIError, match="Expected JSON"):
            client.predict_stream("flow-1", "badjson")


@pytest.mark.parametrize(
    ("events", "match"),
    [
        ([("token", "15 da")], "Incomplete SSE"),
        ([("token", "15 da"), ("abort", "[DONE]"), ("end", "[DONE]")], "aborted"),
    ],
)
def test_partial_streams_raise(events, match):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=_sse(*events), headers={"content-type": "text/event-stream"})

    with _make_client(handler) as client, pytest.raises(FlowiseAPIError, match=match):
        client.predict_stream("flow-1", "q")


@pytest.mark.parametrize("char", ["\u2028", "\u0085"])
def test_sse_keeps_unicode_line_separators_inside_json(char):
    payload = _sse(("token", f"a{char}b"), ("end", "[DONE]"))

    def handler(request: httpx.Request) -> httpx.Response:
        # One byte per network chunk also covers a CRLF split across two chunks.
        chunks = (bytes([b]) for b in payload.replace("\n", "\r\n").encode())
        return httpx.Response(200, content=chunks, headers={"content-type": "text/event-stream"})

    with _make_client(handler) as client:
        assert client.predict_stream("flow-1", "q").text == f"a{char}b"


def test_html_200_is_reported_as_api_error():
    with _make_client(lambda request: httpx.Response(200, html="<html>Login</html>")) as client:
        with pytest.raises(FlowiseAPIError, match="Expected JSON"):
            client.list_chatflows()
        with pytest.raises(FlowiseAPIError, match="Expected JSON"):
            client.predict("flow-1", "q")
