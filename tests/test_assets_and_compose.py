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
    # The 3.1.4 image crashes at startup, so keep both defaults on a tag that boots
    assert image == "flowiseai/flowise:${FLOWISE_IMAGE_TAG:-3.1.3}"
    assert "FLOWISE_IMAGE_TAG=3.1.3\n" in Path(".env.example").read_text(encoding="utf-8")

    ports = [str(p) for p in svc.get("ports") or []]
    assert ports == ["127.0.0.1:3000:3000"]

    extra_hosts = [str(h) for h in svc.get("extra_hosts") or []]
    assert any("host.docker.internal" in h for h in extra_hosts)

    # The image defaults to root, whose home would also make Flowise reject the Faiss path
    assert svc.get("user") == "1000:1000"

    # Flowise runs as non-root USER node (/home/node/.flowise), never /root/.flowise
    raw = compose_path.read_text(encoding="utf-8")
    assert "/home/node/.flowise" in raw
    assert "/root/.flowise" not in raw
    hc = " ".join(str(x) for x in (svc.get("healthcheck") or {}).get("test") or [])
    assert "curl" in hc and "/api/v1/ping" in hc

    # Never embed hardcoded API keys or passwords in compose file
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
        assert "/root/.flowise" not in raw
        assert "ollamaEmbeddings" not in raw
        flow = json.loads(raw)
        assert isinstance(flow.get("nodes"), list) and len(flow["nodes"]) == 3
        assert isinstance(flow.get("edges"), list) and len(flow["edges"]) == 2

        nodes_by_id = {n["id"]: n for n in flow["nodes"]}
        node_names = {n["data"]["name"] for n in flow["nodes"]}
        assert "documentStoreVS" in node_names
        assert "conversationalRetrievalQAChain" in node_names
        assert model_node_name in node_names

        # Verify every edge references real node IDs and declared anchor IDs
        for edge in flow["edges"]:
            src = nodes_by_id[edge["source"]]
            tgt = nodes_by_id[edge["target"]]
            src_handles = set()
            for a in src["data"].get("outputAnchors", []):
                if "id" in a:
                    src_handles.add(a["id"])
                for opt in a.get("options", []):
                    if "id" in opt:
                        src_handles.add(opt["id"])
            tgt_handles = {a["id"] for a in tgt["data"].get("inputAnchors", [])}
            assert edge["sourceHandle"] in src_handles
            assert edge["targetHandle"] in tgt_handles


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


def test_make_up_hands_data_folder_to_the_image_user_first():
    recipe = Path("Makefile").read_text(encoding="utf-8").split("\nup:\n")[1].split("\ndown:")[0]
    assert recipe.index("mkdir -p flowise-data") < recipe.index("chown -R 1000:1000 /home/node/.flowise")
    assert recipe.index("chown") < recipe.index("docker compose up -d")
