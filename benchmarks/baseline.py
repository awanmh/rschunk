"""Pure Python reference baselines (single-threaded and multiprocessing).

Uses the exact same regex patterns, ordering, placeholders, and deterministic
sliding-window chunking rules as the Rust `rschunk` core so parity checks and
benchmark comparisons are strictly apples-to-apples.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

PLACEHOLDER_JWT = "[REDACTED_JWT]"
PLACEHOLDER_API_KEY = "[REDACTED_API_KEY]"
PLACEHOLDER_EMAIL = "[REDACTED_EMAIL]"
PLACEHOLDER_IPV4 = "[REDACTED_IP]"
PLACEHOLDER_PHONE = "[REDACTED_PHONE]"

PATTERN_JWT = r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{16,}"
PATTERN_API_KEY = (
    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{22,}"
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
)
PATTERN_EMAIL = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
PATTERN_IPV4 = (
    r"\b(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\b"
)
PATTERN_PHONE = (
    r"\+[1-9][0-9]{0,2}[-.\s](?:\([0-9]{2,4}\)[-.\s]?|[0-9]{2,4}[-.\s])[0-9]{3,4}[-.\s][0-9]{4}\b"
    r"|\([0-9]{3}\)[-.\s]?[0-9]{3}[-.\s][0-9]{4}\b"
    r"|\b[0-9]{3}[-.\s][0-9]{3}[-.\s][0-9]{4}\b"
)

_COMPILED_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("jwt", re.compile(PATTERN_JWT), PLACEHOLDER_JWT),
    ("api_key", re.compile(PATTERN_API_KEY), PLACEHOLDER_API_KEY),
    ("email", re.compile(PATTERN_EMAIL), PLACEHOLDER_EMAIL),
    ("ipv4", re.compile(PATTERN_IPV4), PLACEHOLDER_IPV4),
    ("phone", re.compile(PATTERN_PHONE), PLACEHOLDER_PHONE),
)


def empty_stats() -> dict[str, int]:
    return {
        "email": 0,
        "ipv4": 0,
        "api_key": 0,
        "jwt": 0,
        "phone": 0,
        "total": 0,
    }


def redact_text_python(text: str) -> tuple[str, dict[str, int]]:
    """Redact PII and secrets using standard-library `re`."""
    stats = empty_stats()
    if not text:
        return text, stats

    current = text
    for key, pattern, placeholder in _COMPILED_RULES:
        current, count = pattern.subn(placeholder, current)
        if count:
            stats[key] += count
            stats["total"] += count
    return current, stats


def chunk_text_python(
    text: str,
    chunk_size: int,
    overlap: int,
    mode: str = "chars",
) -> list[str]:
    """Deterministic sliding-window chunker mirroring `src/chunker.rs`."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})")
    if mode not in ("chars", "words"):
        raise ValueError(f"unsupported chunk mode '{mode}'; expected 'chars' or 'words'")

    if not text.strip():
        return []

    step = chunk_size - overlap
    chunks: list[str] = []

    if mode == "chars":
        length = len(text)
        start = 0
        while start < length:
            end = min(start + chunk_size, length)
            chunks.append(text[start:end])
            if end == length:
                break
            start += step
    else:
        words = text.split()
        length = len(words)
        start = 0
        while start < length:
            end = min(start + chunk_size, length)
            chunks.append(" ".join(words[start:end]))
            if end == length:
                break
            start += step

    return chunks


def _process_lines_chunk(
    args: tuple[list[tuple[int, str]], str, int, int, str, str | None],
) -> tuple[list[str], int, dict[str, int]]:
    """Worker routine shared by single-threaded and multiprocessing baselines."""
    lines, text_field, chunk_size, overlap, mode, id_field = args
    encoded_lines: list[str] = []
    chunk_count = 0
    totals = empty_stats()

    for doc_idx, raw_line in lines:
        obj = json.loads(raw_line)
        raw_text = obj[text_field]
        if not isinstance(raw_text, str):
            raise ValueError(f"non-string field '{text_field}' at doc {doc_idx}")
        doc_id: Any = obj[id_field] if (id_field is not None and id_field in obj) else doc_idx

        cleaned, stats = redact_text_python(raw_text)
        chunks = chunk_text_python(cleaned, chunk_size, overlap, mode)
        total_chunks = len(chunks)

        for chunk_idx, chunk in enumerate(chunks):
            record = {
                "doc_id": doc_id,
                "chunk_index": chunk_idx,
                "total_chunks": total_chunks,
                "text": chunk,
                "redaction_stats": stats,
            }
            encoded_lines.append(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

        chunk_count += total_chunks
        for key in ("email", "ipv4", "api_key", "jwt", "phone", "total"):
            totals[key] += stats[key]

    return encoded_lines, chunk_count, totals


def process_jsonl_python_single(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
    chunk_size: int = 160,
    overlap: int = 32,
    mode: str = "chars",
    id_field: str | None = None,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Single-threaded streaming JSONL processor using stdlib `json` + `re`."""
    start = time.perf_counter()
    bytes_read = 0
    bytes_written = 0
    chunks_written = 0
    doc_index = 0
    total_stats = empty_stats()
    batch: list[tuple[int, str]] = []

    with (
        open(input_path, "r", encoding="utf-8") as fin,
        open(output_path, "w", encoding="utf-8") as fout,
    ):
        for raw in fin:
            bytes_read += len(raw.encode("utf-8"))
            if not raw.strip():
                continue
            batch.append((doc_index, raw.rstrip("\r\n")))
            doc_index += 1
            if len(batch) >= batch_size:
                encoded, count, st = _process_lines_chunk(
                    (batch, text_field, chunk_size, overlap, mode, id_field)
                )
                payload = "".join(encoded)
                fout.write(payload)
                bytes_written += len(payload.encode("utf-8"))
                chunks_written += count
                for k in total_stats:
                    total_stats[k] += st[k]
                batch.clear()

        if batch:
            encoded, count, st = _process_lines_chunk(
                (batch, text_field, chunk_size, overlap, mode, id_field)
            )
            payload = "".join(encoded)
            fout.write(payload)
            bytes_written += len(payload.encode("utf-8"))
            chunks_written += count
            for k in total_stats:
                total_stats[k] += st[k]

    elapsed = time.perf_counter() - start
    return {
        "documents_processed": doc_index,
        "chunks_written": chunks_written,
        "bytes_read": bytes_read,
        "bytes_written": bytes_written,
        "redaction_stats": total_stats,
        "elapsed_seconds": elapsed,
    }


def process_jsonl_python_multiprocessing(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
    chunk_size: int = 160,
    overlap: int = 32,
    mode: str = "chars",
    id_field: str | None = None,
    batch_size: int = 2048,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Multi-process streaming JSONL processor using `ProcessPoolExecutor`.

    Submits bounded batches to workers and writes outputs in original document
    order while keeping in-flight memory bounded.
    """
    workers = max_workers or (os.cpu_count() or 1)
    max_in_flight = workers * 2
    start = time.perf_counter()
    bytes_read = 0
    bytes_written = 0
    chunks_written = 0
    doc_index = 0
    total_stats = empty_stats()
    batch: list[tuple[int, str]] = []

    def _drain_one(pending: list[Any], fout: Any) -> None:
        nonlocal bytes_written, chunks_written
        encoded, count, st = pending.pop(0).result()
        payload = "".join(encoded)
        fout.write(payload)
        bytes_written += len(payload.encode("utf-8"))
        chunks_written += count
        for k in total_stats:
            total_stats[k] += st[k]

    with (
        open(input_path, "r", encoding="utf-8") as fin,
        open(output_path, "w", encoding="utf-8") as fout,
        ProcessPoolExecutor(max_workers=workers) as executor,
    ):
        pending: list[Any] = []
        for raw in fin:
            bytes_read += len(raw.encode("utf-8"))
            if not raw.strip():
                continue
            batch.append((doc_index, raw.rstrip("\r\n")))
            doc_index += 1
            if len(batch) >= batch_size:
                pending.append(
                    executor.submit(
                        _process_lines_chunk,
                        (batch, text_field, chunk_size, overlap, mode, id_field),
                    )
                )
                batch = []
                while len(pending) >= max_in_flight:
                    _drain_one(pending, fout)

        if batch:
            pending.append(
                executor.submit(
                    _process_lines_chunk,
                    (batch, text_field, chunk_size, overlap, mode, id_field),
                )
            )
            batch = []

        while pending:
            _drain_one(pending, fout)

    elapsed = time.perf_counter() - start
    return {
        "documents_processed": doc_index,
        "chunks_written": chunks_written,
        "bytes_read": bytes_read,
        "bytes_written": bytes_written,
        "redaction_stats": total_stats,
        "elapsed_seconds": elapsed,
    }
