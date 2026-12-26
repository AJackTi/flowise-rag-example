"""Command-line interface for flowise-rag-example."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from flowise_rag.client import FlowiseAPIError, FlowiseClient
from flowise_rag.config import ConfigError, Settings, load_settings
from flowise_rag.files import UnsafePathError, collect_safe_files, resolve_safe_file
from flowise_rag.mock_server import MockFlowiseServer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flowise-rag",
        description="CLI for Flowise v3.1 Visual RAG Document Stores & Prediction REST/SSE API.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ping", help="Check Flowise server health via GET /api/v1/ping.")

    p_stores = sub.add_parser("stores", help="List Document Stores or inspect one by --store-id.")
    p_stores.add_argument("--store-id", type=str, default=None)

    p_upsert = sub.add_parser("upsert", help="Upload & upsert documents into a Flowise Document Store.")
    p_upsert.add_argument("--store-id", type=str, default=None)
    p_upsert.add_argument("--docs-dir", type=Path, default=None)
    p_upsert.add_argument("--file", type=Path, action="append", default=None)
    p_upsert.add_argument("--doc-id", type=str, default=None)
    p_upsert.add_argument("--chunk-size", type=int, default=500)
    p_upsert.add_argument("--chunk-overlap", type=int, default=80)
    p_upsert.add_argument("--metadata", type=str, default=None, help='Optional JSON object, e.g. \'{"env":"demo"}\'.')
    p_upsert.add_argument("--no-replace", action="store_true", help="Add the files as a new loader instead of replacing --doc-id. A Faiss store still only searches the last upserted loader.")

    p_chunks = sub.add_parser("chunks", help="Inspect chunks parsed by Flowise for a document loader.")
    p_chunks.add_argument("--store-id", type=str, default=None)
    p_chunks.add_argument("--file-id", type=str, required=True)
    p_chunks.add_argument("--page", type=int, default=1)

    p_query = sub.add_parser("query", help="Debug raw Vector Store retrieval without calling an LLM.")
    p_query.add_argument("question", type=str)
    p_query.add_argument("--store-id", type=str, default=None)

    sub.add_parser("chatflows", help="List available Flowise Chatflows / Agentflows.")

    p_ask = sub.add_parser("ask", help="Query a Flowise RAG Chatflow (JSON or live SSE --stream).")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--chatflow-id", type=str, default=None)
    p_ask.add_argument("--session-id", type=str, default=None)
    p_ask.add_argument("--stream", action="store_true")
    p_ask.add_argument("--no-sources", action="store_true")

    p_chat = sub.add_parser("chat", help="Interactive multi-turn RAG chat via Flowise sessionId memory.")
    p_chat.add_argument("--chatflow-id", type=str, default=None)
    p_chat.add_argument("--session-id", type=str, default="demo-1")
    p_chat.add_argument("--stream", action="store_true")

    p_msgs = sub.add_parser("messages", help="Inspect persisted Flowise chat messages for a session.")
    p_msgs.add_argument("--chatflow-id", type=str, default=None)
    p_msgs.add_argument("--session-id", type=str, default=None)

    p_clear = sub.add_parser("clear-session", help="Delete chat messages for a Flowise session.")
    p_clear.add_argument("--chatflow-id", type=str, default=None)
    p_clear.add_argument("--session-id", type=str, required=True)

    sub.add_parser(
        "demo-offline",
        help="Run the full 7-step Flowise RAG workflow locally using an ephemeral 127.0.0.1 mock server.",
    )
    return parser


def _require_id(explicit: str | None, fallback: str | None, flag_name: str, env_name: str) -> str:
    val = (explicit or fallback or "").strip()
    if not val:
        raise ConfigError(
            f"Missing {flag_name}. Pass {flag_name} <id> or set {env_name} in your .env file."
        )
    return val


def _preview(text: str, limit: int = 160) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[:limit].rstrip() + "..."


def _parse_metadata_json(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --metadata JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("--metadata must be a JSON object (e.g. '{\"env\": \"demo\"}').")
    return parsed


def _cmd_demo_offline(settings: Settings) -> int:
    with MockFlowiseServer() as srv:
        local_settings = Settings(
            base_url=srv.base_url,
            api_key="offline-demo-key",
            store_id=srv.default_store_id,
            doc_id=srv.default_loader_id,
            chatflow_id=srv.default_chatflow_id,
            docs_dir=settings.docs_dir,
            timeout_seconds=settings.timeout_seconds,
            max_upload_bytes=settings.max_upload_bytes,
        )
        with FlowiseClient(local_settings) as client:
            print(f"[1/7] Ping ({srv.base_url}) -> {client.ping()}")

            stores = client.list_document_stores()
            print(f"[2/7] Document Stores -> {len(stores)} store(s): {stores[0].id} ({stores[0].name})")

            files = collect_safe_files(local_settings.docs_dir, max_bytes=local_settings.max_upload_bytes)
            up = client.upsert_document_files(
                store_id=srv.default_store_id,
                file_paths=files,
                base_dir=local_settings.docs_dir,
                doc_id=srv.default_loader_id,
                metadata={"source_app": "flowise-rag-example"},
                replace_existing=True,
            )
            print(
                f"[3/7] Upsert {len(files)} files -> Added={up.num_added}, Updated={up.num_updated}, "
                f"Deleted={up.num_deleted} (docId={up.doc_id})"
            )

            page = client.list_chunks(srv.default_store_id, srv.default_loader_id, page_no=1)
            print(f"[4/7] Inspect Chunks -> {page.count} total chunk(s); sample:")
            for c in page.chunks[:2]:
                meta = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
                print(f"      - Chunk #{c.get('chunkNo')} ({meta.get('source')}): {_preview(str(c.get('pageContent') or ''), 110)}")

            vq = client.query_vector_store(srv.default_store_id, "ngân sách học tập EXP-LEARN")
            print(f"[5/7] Raw Vector Query ({vq.time_taken_ms} ms) -> {len(vq.docs)} hit(s):")
            for d in vq.docs[:2]:
                print(f"      - {d['metadata'].get('source')}: {_preview(d['pageContent'], 110)}")

            print("[6/7] Streaming RAG Prediction (SSE) ->")
            print("      Answer: ", end="", flush=True)
            res = client.predict_stream(
                chatflow_id=srv.default_chatflow_id,
                question="Nhân viên chính thức có bao nhiêu ngày nghỉ phép năm và quy trình duyệt?",
                session_id="offline-demo-session",
                on_token=lambda tok: print(tok, end="", flush=True),
            )
            print("\n      Sources (sourceDocuments):")
            for doc in res.source_documents:
                print(f"      - {doc.metadata.get('source')}: {_preview(doc.page_content, 100)}")

            msgs = client.get_chat_messages(srv.default_chatflow_id, session_id="offline-demo-session")
            client.delete_chat_messages(srv.default_chatflow_id, session_id="offline-demo-session")
            print(f"[7/7] Session History -> inspected {len(msgs)} message(s) and cleared cleanly.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        if args.command == "demo-offline":
            return _cmd_demo_offline(settings)

        with FlowiseClient(settings) as client:
            if args.command == "ping":
                print(f"OK ({settings.base_url}): {client.ping()}")
                return 0

            if args.command == "stores":
                if args.store_id:
                    st = client.get_document_store(args.store_id)
                    print(f"{st.id} | {st.name} | status={st.status} | chunks={st.total_chunks}")
                    for loader in st.loaders:
                        print(f"  - loader id={loader.get('id')} name={loader.get('loaderName')}")
                    return 0
                stores = client.list_document_stores()
                if not stores:
                    print("(No Document Stores found.)")
                    return 0
                for st in stores:
                    print(f"- {st.id} | {st.name} | status={st.status} | chunks={st.total_chunks}")
                return 0

            if args.command == "upsert":
                store_id = _require_id(args.store_id, settings.store_id, "--store-id", "FLOWISE_STORE_ID")
                doc_id = _require_id(args.doc_id, settings.doc_id, "--doc-id", "FLOWISE_DOC_ID")
                docs_dir = args.docs_dir if args.docs_dir is not None else settings.docs_dir
                meta = _parse_metadata_json(args.metadata)
                if args.file:
                    files = [
                        resolve_safe_file(f, docs_dir, max_bytes=settings.max_upload_bytes)
                        for f in args.file
                    ]
                else:
                    files = collect_safe_files(docs_dir, max_bytes=settings.max_upload_bytes)
                res = client.upsert_document_files(
                    store_id=store_id,
                    file_paths=files,
                    base_dir=docs_dir,
                    doc_id=doc_id,
                    metadata=meta,
                    replace_existing=not args.no_replace,
                    chunk_size=args.chunk_size,
                    chunk_overlap=args.chunk_overlap,
                )
                print(
                    f"Upsert OK -> Added={res.num_added}, Updated={res.num_updated}, "
                    f"Skipped={res.num_skipped}, Deleted={res.num_deleted}, docId={res.doc_id}"
                )
                return 0

            if args.command == "chunks":
                store_id = _require_id(args.store_id, settings.store_id, "--store-id", "FLOWISE_STORE_ID")
                page = client.list_chunks(store_id, args.file_id, page_no=args.page)
                print(f"Chunks (page {page.current_page}, total={page.count}):")
                for c in page.chunks:
                    meta = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
                    print(f"- Chunk #{c.get('chunkNo')} ({meta.get('source')}): {_preview(str(c.get('pageContent') or ''))}")
                return 0

            if args.command == "query":
                store_id = _require_id(args.store_id, settings.store_id, "--store-id", "FLOWISE_STORE_ID")
                vq = client.query_vector_store(store_id, args.question)
                print(f"Vector Query ({vq.time_taken_ms} ms) -> {len(vq.docs)} hit(s):")
                for idx, d in enumerate(vq.docs, start=1):
                    src = (d.get("metadata") or {}).get("source", "unknown")
                    print(f"{idx}. [{src}] {_preview(str(d.get('pageContent') or ''), 200)}")
                return 0

            if args.command == "chatflows":
                flows = client.list_chatflows()
                if not flows:
                    print("(No Chatflows found.)")
                    return 0
                for fl in flows:
                    print(f"- {fl.id} | {fl.name} | type={fl.flow_type} | deployed={fl.deployed}")
                return 0

            if args.command == "ask":
                if not args.question or not args.question.strip():
                    raise ValueError("Question must not be empty.")
                chatflow_id = _require_id(args.chatflow_id, settings.chatflow_id, "--chatflow-id", "FLOWISE_CHATFLOW_ID")
                return_sources = not args.no_sources
                if args.stream:
                    res = client.predict_stream(
                        chatflow_id=chatflow_id,
                        question=args.question,
                        session_id=args.session_id,
                        return_source_documents=return_sources,
                        on_token=lambda tok: print(tok, end="", flush=True),
                    )
                    print()
                else:
                    res = client.predict(
                        chatflow_id=chatflow_id,
                        question=args.question,
                        session_id=args.session_id,
                        return_source_documents=return_sources,
                    )
                    print(res.text)
                if return_sources and res.source_documents:
                    print("\n=== Sources (sourceDocuments) ===")
                    for doc in res.source_documents:
                        print(f"- {doc.metadata.get('source', 'unknown')}: {_preview(doc.page_content, 140)}")
                return 0

            if args.command == "chat":
                if not args.session_id or not args.session_id.strip():
                    raise ValueError("--session-id must not be empty.")
                chatflow_id = _require_id(args.chatflow_id, settings.chatflow_id, "--chatflow-id", "FLOWISE_CHATFLOW_ID")
                print(
                    f"Flowise RAG Chat (chatflow={chatflow_id}, session={args.session_id}). "
                    "Type /quit or Ctrl-D to exit."
                )
                while True:
                    try:
                        q = input("\nYou> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nBye!")
                        return 0
                    if not q:
                        continue
                    if q.lower() in {"/quit", "/exit", "quit", "exit"}:
                        print("Bye!")
                        return 0
                    try:
                        if args.stream:
                            print("Assistant> ", end="", flush=True)
                            res = client.predict_stream(
                                chatflow_id=chatflow_id,
                                question=q,
                                session_id=args.session_id,
                                on_token=lambda tok: print(tok, end="", flush=True),
                            )
                            print()
                        else:
                            res = client.predict(
                                chatflow_id=chatflow_id,
                                question=q,
                                session_id=args.session_id,
                            )
                            print(f"Assistant> {res.text}")
                        if res.source_documents:
                            srcs = sorted({str(d.metadata.get("source", "unknown")) for d in res.source_documents})
                            print(f"Sources: {', '.join(srcs)}")
                    except (FlowiseAPIError, ValueError) as exc:
                        print(f"Error: {exc}", file=sys.stderr)

            if args.command == "messages":
                chatflow_id = _require_id(args.chatflow_id, settings.chatflow_id, "--chatflow-id", "FLOWISE_CHATFLOW_ID")
                msgs = client.get_chat_messages(chatflow_id, session_id=args.session_id)
                for m in msgs:
                    print(f"- [{m.role}] {_preview(m.content, 180)}")
                return 0

            if args.command == "clear-session":
                if not args.session_id or not args.session_id.strip():
                    raise ValueError("--session-id must not be empty.")
                chatflow_id = _require_id(args.chatflow_id, settings.chatflow_id, "--chatflow-id", "FLOWISE_CHATFLOW_ID")
                session_id = args.session_id.strip()
                client.delete_chat_messages(chatflow_id, session_id=session_id)
                print(f"Cleared session '{session_id}' on chatflow '{chatflow_id}'.")
                return 0

    except (ConfigError, UnsafePathError, FlowiseAPIError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
