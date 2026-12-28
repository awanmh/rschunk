"""rschunk — High-performance Pre-LLM Privacy Sanitizer & Text Chunking Engine."""

from __future__ import annotations

from typing import Literal, TypedDict

from rschunk._rschunk import (
    __version__,
    chunk_text,
    process_batch,
    process_jsonl_file,
    redact_text,
)

ChunkMode = Literal["chars", "words"]


class RedactionStats(TypedDict):
    """Counts of redacted entities per category."""

    email: int
    ipv4: int
    api_key: int
    jwt: int
    phone: int
    total: int


class ChunkRecord(TypedDict):
    """Sanitized chunk record produced by :func:`process_batch` or JSONL output."""

    doc_id: int | str
    chunk_index: int
    total_chunks: int
    text: str
    redaction_stats: RedactionStats


class FileProcessSummary(TypedDict):
    """Execution summary returned by :func:`process_jsonl_file`."""

    documents_processed: int
    chunks_written: int
    bytes_read: int
    bytes_written: int
    redaction_stats: RedactionStats
    elapsed_seconds: float


__all__ = [
    "__version__",
    "ChunkMode",
    "ChunkRecord",
    "FileProcessSummary",
    "RedactionStats",
    "chunk_text",
    "process_batch",
    "process_jsonl_file",
    "redact_text",
]
