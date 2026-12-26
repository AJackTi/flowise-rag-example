"""Path-safe upload file validation and Flowise loader selection."""

from __future__ import annotations

from pathlib import Path

TEXT_UPLOAD_EXTENSIONS = frozenset({".md", ".txt"})
PDF_UPLOAD_EXTENSIONS = frozenset({".pdf"})
ALLOWED_UPLOAD_EXTENSIONS = TEXT_UPLOAD_EXTENSIONS | PDF_UPLOAD_EXTENSIONS


class UnsafePathError(ValueError):
    """Raised when an upload path violates boundary, type, or size restrictions."""


def resolve_safe_file(path: Path, base_dir: Path, max_bytes: int) -> Path:
    """Validate that `path` stays inside `base_dir`, has an allowed type, and fits `max_bytes`."""
    base_resolved = base_dir.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise UnsafePathError(
            f"Path {path} resolves outside allowed directory {base_dir}."
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"Upload file not found: {path}")

    rel_parts = resolved.relative_to(base_resolved).parts
    if any(part.startswith(".") for part in rel_parts):
        raise UnsafePathError(f"Hidden files are not permitted for upload: {path}")

    if resolved.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
        raise UnsafePathError(
            f"Unsupported file extension {resolved.suffix!r} for {path}. "
            f"Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}."
        )

    size = resolved.stat().st_size
    if size == 0:
        raise UnsafePathError(f"File is empty: {path}")
    if size > max_bytes:
        raise UnsafePathError(
            f"File {path.name} exceeds max upload size ({size} > {max_bytes} bytes)."
        )
    return resolved


def collect_safe_files(docs_dir: Path, max_bytes: int) -> list[Path]:
    """Collect validated upload files under `docs_dir`, deduplicating canonical symlinks."""
    if not docs_dir.exists() or not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    base_resolved = docs_dir.resolve()
    collected: list[Path] = []
    seen_resolved: set[Path] = set()

    for entry in sorted(docs_dir.rglob("*")):
        rel_parts = entry.relative_to(docs_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if entry.is_dir() and not entry.is_symlink():
            continue
        if entry.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
            continue

        resolved = entry.resolve()
        if not resolved.is_relative_to(base_resolved):
            raise UnsafePathError(
                f"Path {entry} resolves outside allowed directory {docs_dir}."
            )
        if not resolved.is_file() or resolved in seen_resolved:
            continue
        resolved_rel = resolved.relative_to(base_resolved)
        if any(part.startswith(".") for part in resolved_rel.parts):
            continue
        if resolved.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
            continue

        validated = resolve_safe_file(resolved, base_resolved, max_bytes=max_bytes)
        seen_resolved.add(validated)
        collected.append(validated)

    return collected


def infer_loader_name(paths: list[Path]) -> str:
    """Infer Flowise Document Store loader name (`textFile` or `pdfFile`); reject mixed batches."""
    if not paths:
        raise ValueError("At least one file is required to infer a Flowise loader.")
    exts = {p.suffix.lower() for p in paths}
    has_text = bool(exts & TEXT_UPLOAD_EXTENSIONS)
    has_pdf = bool(exts & PDF_UPLOAD_EXTENSIONS)
    if has_text and has_pdf:
        raise ValueError(
            "Cannot mix .pdf and .md/.txt files in a single Flowise Document Store upsert call. "
            "Upload text/Markdown files and PDF files in separate upsert batches."
        )
    if has_pdf:
        return "pdfFile"
    if has_text:
        return "textFile"
    raise ValueError(f"Unsupported upload extensions: {sorted(exts)}")
