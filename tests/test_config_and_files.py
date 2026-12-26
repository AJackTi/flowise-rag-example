import os
from pathlib import Path

import pytest

from flowise_rag.config import ConfigError, Settings, load_settings
from flowise_rag.files import (
    UnsafePathError,
    collect_safe_files,
    infer_loader_name,
    resolve_safe_file,
)


def test_load_settings_defaults_and_non_mutating_dotenv(monkeypatch, tmp_path):
    for key in [
        "RAG_ENV_FILE",
        "FLOWISE_BASE_URL",
        "FLOWISE_API_KEY",
        "FLOWISE_STORE_ID",
        "FLOWISE_DOC_ID",
        "FLOWISE_CHATFLOW_ID",
        "FLOWISE_DOCS_DIR",
        "FLOWISE_TIMEOUT_SECONDS",
        "FLOWISE_MAX_UPLOAD_MB",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "FLOWISE_BASE_URL=http://127.0.0.1:3000/\nFLOWISE_TIMEOUT_SECONDS=45\n",
        encoding="utf-8",
    )
    settings = load_settings(env_file=env_file)
    assert settings.base_url == "http://127.0.0.1:3000"
    assert settings.timeout_seconds == 45.0
    assert settings.api_key is None
    assert settings.max_upload_bytes == 10 * 1024 * 1024
    assert "FLOWISE_TIMEOUT_SECONDS" not in os.environ

    # .env.example keeps API key blank
    example = load_settings(env_file=Path(".env.example"))
    assert example.api_key is None


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("FLOWISE_BASE_URL", "ftp://127.0.0.1:3000", "FLOWISE_BASE_URL"),
        ("FLOWISE_BASE_URL", "not-a-url", "FLOWISE_BASE_URL"),
        ("FLOWISE_BASE_URL", "http://127.0.0.1:abc", "FLOWISE_BASE_URL"),
        ("FLOWISE_BASE_URL", "http://127.0.0.1:99999", "FLOWISE_BASE_URL"),
        ("FLOWISE_TIMEOUT_SECONDS", "0", "FLOWISE_TIMEOUT_SECONDS"),
        ("FLOWISE_TIMEOUT_SECONDS", "nan", "FLOWISE_TIMEOUT_SECONDS"),
        ("FLOWISE_TIMEOUT_SECONDS", "inf", "FLOWISE_TIMEOUT_SECONDS"),
        ("FLOWISE_MAX_UPLOAD_MB", "0", "FLOWISE_MAX_UPLOAD_MB"),
    ],
)
def test_load_settings_rejects_invalid_values(monkeypatch, tmp_path, key, value, match):
    monkeypatch.setenv(key, value)
    with pytest.raises(ConfigError, match=match):
        load_settings(env_file=tmp_path / ".env.missing")


def test_settings_repr_hides_api_key():
    assert "s3cret" not in repr(Settings(api_key="s3cret"))


def test_file_safety_blocks_traversal_symlinks_oversize_and_deduplicates(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("SECRET", encoding="utf-8")

    with pytest.raises(UnsafePathError):
        resolve_safe_file(docs / ".." / "outside.md", docs, max_bytes=1024)

    ok = docs / "policy.md"
    ok.write_text("# Policy\nHello.\n", encoding="utf-8")
    (docs / "alias.md").symlink_to(ok)
    hidden = docs / ".secret.md"
    hidden.write_text("HIDDEN", encoding="utf-8")
    (docs / "link_hidden.md").symlink_to(hidden)
    binary = docs / "raw.bin"
    binary.write_bytes(b"\x00\x01\x02")
    (docs / "link_bin.md").symlink_to(binary)

    files = collect_safe_files(docs, max_bytes=1024)
    assert [f.name for f in files] == ["policy.md"]

    # Size limit check
    big = docs / "big.txt"
    big.write_text("x" * 2048, encoding="utf-8")
    with pytest.raises(UnsafePathError, match="size"):
        resolve_safe_file(big, docs, max_bytes=1024)

    # External symlink check
    big.unlink()
    (docs / "escape.md").symlink_to(outside)
    with pytest.raises(UnsafePathError):
        collect_safe_files(docs, max_bytes=1024)


def test_infer_loader_name_handles_text_pdf_and_rejects_mixed(tmp_path):
    md = tmp_path / "a.md"
    txt = tmp_path / "b.txt"
    pdf = tmp_path / "c.pdf"
    assert infer_loader_name([md, txt]) == "textFile"
    assert infer_loader_name([pdf]) == "pdfFile"
    with pytest.raises(ValueError, match="mix"):
        infer_loader_name([md, pdf])
