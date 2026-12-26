import json
from pathlib import Path

import yaml


def test_docker_compose_is_single_container_pinned_and_loopback_only():
    compose_path = Path("docker-compose.yml")
    assert compose_path.is_file()
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))

    services = data.get("services") or {}
    assert list(services.keys()) == ["flowise"]
    svc = services["flowise"]

    image = str(svc["image"])
    assert image.startswith("flowiseai/flowise:")
    assert ":latest" not in image
    assert "3.1.4" in image

    ports = [str(p) for p in svc.get("ports") or []]
    assert ports == ["127.0.0.1:3000:3000"]

    extra_hosts = [str(h) for h in svc.get("extra_hosts") or []]
    assert any("host.docker.internal" in h for h in extra_hosts)

    # Never embed hardcoded API keys or passwords in compose file
    raw = compose_path.read_text(encoding="utf-8")
    for bad in ("sk-", "AIza", "FLOWISE_PASSWORD="):
        assert bad not in raw


def test_chatflow_templates_are_valid_and_secret_free():
    expected = {
        Path("flows/rag-chatflow-ollama.json"): "chatOllama",
        Path("flows/rag-chatflow-openai.json"): "chatOpenAI",
    }
    for path, model_node_name in expected.items():
        assert path.is_file(), f"Missing template: {path}"
        raw = path.read_text(encoding="utf-8")
        assert "sk-" not in raw and "AIza" not in raw
        flow = json.loads(raw)
        assert isinstance(flow.get("nodes"), list) and len(flow["nodes"]) >= 3
        assert isinstance(flow.get("edges"), list) and len(flow["edges"]) >= 2

        node_names = {n["data"]["name"] for n in flow["nodes"]}
        assert "documentStore" in node_names
        assert "conversationalRetrievalQAChain" in node_names
        assert model_node_name in node_names


def test_skyline_tech_sample_docs_exist_and_are_non_empty():
    docs_dir = Path("data/docs")
    expected_files = [
        "leave_policy.md",
        "expense_guide.md",
        "it_support.md",
        "remote_work.md",
    ]
    for fname in expected_files:
        p = docs_dir / fname
        assert p.is_file(), f"Missing sample doc: {p}"
        assert len(p.read_text(encoding="utf-8").strip()) > 150
