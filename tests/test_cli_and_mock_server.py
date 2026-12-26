from flowise_rag.cli import main
from flowise_rag.mock_server import MockFlowiseServer


def test_mock_server_binds_strictly_to_loopback_and_shuts_down_cleanly():
    with MockFlowiseServer() as srv:
        assert srv.host == "127.0.0.1"
        assert srv.port > 0
        assert srv.base_url.startswith("http://127.0.0.1:")


def test_cli_demo_offline_and_subcommands_end_to_end(monkeypatch, tmp_path, capsys):
    for key in [
        "RAG_ENV_FILE",
        "FLOWISE_BASE_URL",
        "FLOWISE_API_KEY",
        "FLOWISE_STORE_ID",
        "FLOWISE_DOC_ID",
        "FLOWISE_CHATFLOW_ID",
        "FLOWISE_DOCS_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RAG_ENV_FILE", str(tmp_path / ".env.missing"))

    # 1. Full 7-step offline demo runs end-to-end with zero Docker
    assert main(["demo-offline"]) == 0
    demo_out = capsys.readouterr().out
    assert "pong" in demo_out
    assert "leave_policy.md" in demo_out
    assert "sourceDocuments" in demo_out or "Sources" in demo_out

    # 2. Individual CLI subcommands against MockFlowiseServer
    with MockFlowiseServer() as srv:
        monkeypatch.setenv("FLOWISE_BASE_URL", srv.base_url)
        monkeypatch.setenv("FLOWISE_STORE_ID", srv.default_store_id)
        monkeypatch.setenv("FLOWISE_CHATFLOW_ID", srv.default_chatflow_id)

        assert main(["ping"]) == 0
        assert "pong" in capsys.readouterr().out

        assert main(["stores"]) == 0
        assert srv.default_store_id in capsys.readouterr().out

        assert main(["upsert", "--metadata", '{"env":"test"}']) == 0
        assert "Added" in capsys.readouterr().out

        assert main(["chunks", "--file-id", srv.default_loader_id]) == 0
        assert "Chunk" in capsys.readouterr().out

        assert main(["query", "ngân sách học tập EXP-LEARN"]) == 0
        assert "expense_guide.md" in capsys.readouterr().out

        assert main(["chatflows"]) == 0
        assert srv.default_chatflow_id in capsys.readouterr().out

        assert main(["ask", "Nhân viên được mấy ngày phép năm?", "--session-id", "s1", "--stream"]) == 0
        ask_out = capsys.readouterr().out
        assert "15" in ask_out
        assert "leave_policy.md" in ask_out

        assert main(["messages", "--session-id", "s1"]) == 0
        assert "userMessage" in capsys.readouterr().out

        assert main(["clear-session", "--session-id", "s1"]) == 0
        capsys.readouterr()

        # Validation error paths
        assert main(["ask", "   "]) != 0
        assert "empty" in capsys.readouterr().err.lower()

        assert main(["upsert", "--metadata", "{bad json"]) != 0
        assert "metadata" in capsys.readouterr().err.lower()

        monkeypatch.delenv("FLOWISE_STORE_ID", raising=False)
        assert main(["query", "test"]) != 0
        assert "store-id" in capsys.readouterr().err.lower()
