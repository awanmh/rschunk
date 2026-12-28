"""Pure Python reference baselines (original and optimized).

All four baselines enforce the exact same regex patterns, boundary rules,
rule ordering, placeholders, deterministic sliding-window chunking, and output
schema as the Rust `rschunk` core:

1. `process_jsonl_python_single` — Original stdlib `json` + `re`, text I/O.
2. `process_jsonl_python_multiprocessing` — Original `ProcessPoolExecutor`.
3. `process_jsonl_python_opt_single` — Optimized Python using `orjson`,
   exact C-level literal guards, binary 1 MiB buffered I/O, and no double UTF-8 encoding.
4. `process_jsonl_python_opt_multiprocessing` — Optimized `ProcessPoolExecutor`
   returning a single `bytes` blob per micro-batch to minimize IPC overhead.
"""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

try:
    import orjson
except ImportError:  # pragma: no cover - optional benchmark dependency
    orjson = None  # type: ignore[assignment]

PLACEHOLDER_JWT = "[REDACTED_JWT]"
PLACEHOLDER_API_KEY = "[REDACTED_API_KEY]"
PLACEHOLDER_EMAIL = "[REDACTED_EMAIL]"
PLACEHOLDER_IPV4 = "[REDACTED_IP]"
PLACEHOLDER_PHONE = "[REDACTED_PHONE]"

PATTERN_JWT = r"e[yw][A-Za-z0-9_-]{9,}\.e[yw][A-Za-z0-9_-]{9,}\.[A-Za-z0-9_-]{16,}"
PATTERN_API_KEY = (
    r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"
    r"|sk_(?:live|test)_[A-Za-z0-9]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{22,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
)
PATTERN_EMAIL = r"[A-Za-z0-9\u00c0-\u024f._%+-]+@[A-Za-z0-9\u00c0-\u024f.-]+\.[A-Za-z]{2,}"
PATTERN_IPV4 = (
    r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
)
PATTERN_PHONE = (
    r"\+[1-9][0-9]{0,2}[-.\s](?:\([0-9]{2,4}\)[-.\s]?|[0-9]{2,4}[-.\s])[0-9]{3,4}[-.\s][0-9]{4}"
    r"|\+[1-9][0-9]{7,14}"
    r"|\([0-9]{3}\)[-.\s]?[0-9]{3}[-.\s][0-9]{4}"
    r"|[0-9]{3}[-.\s][0-9]{3}[-.\s][0-9]{4}"
)

_RE_JWT = re.compile(PATTERN_JWT)
_RE_API_KEY = re.compile(PATTERN_API_KEY)
_RE_EMAIL = re.compile(PATTERN_EMAIL)
_RE_IPV4 = re.compile(PATTERN_IPV4)
_RE_PHONE = re.compile(PATTERN_PHONE)

_COMPILED_RULES: tuple[tuple[str, re.Pattern[str], str, bool], ...] = (
    ("jwt", _RE_JWT, PLACEHOLDER_JWT, False),
    ("api_key", _RE_API_KEY, PLACEHOLDER_API_KEY, False),
    ("email", _RE_EMAIL, PLACEHOLDER_EMAIL, False),
    ("ipv4", _RE_IPV4, PLACEHOLDER_IPV4, True),
    ("phone", _RE_PHONE, PLACEHOLDER_PHONE, False),
)

# Exact necessary guard for phone regex: minimum length 10 (`+` + 8 digits is 9; min match is 9) and an ASCII digit.
_RE_HAS_DIGIT = re.compile(r"[0-9]")
_HAS_DIGIT = _RE_HAS_DIGIT.search

IO_BUFFER_BYTES = 1024 * 1024


def empty_stats() -> dict[str, int]:
    return {
        "email": 0,
        "ipv4": 0,
        "api_key": 0,
        "jwt": 0,
        "phone": 0,
        "total": 0,
    }


def _is_ascii_alnum(ch: str) -> bool:
    return ("0" <= ch <= "9") or ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _has_valid_boundaries(text: str, start: int, end: int, check_dotted_digits: bool) -> bool:
    if start > 0 and _is_ascii_alnum(text[start - 1]):
        return False
    if end < len(text) and _is_ascii_alnum(text[end]):
        return False
    if check_dotted_digits:
        if start >= 2 and text[start - 1] == "." and "0" <= text[start - 2] <= "9":
            return False
        if end + 1 < len(text) and text[end] == "." and "0" <= text[end + 1] <= "9":
            return False
    return True


def _replace_bounded(
    text: str,
    pattern: re.Pattern[str],
    placeholder: str,
    check_dotted_digits: bool,
) -> tuple[str, int]:
    parts: list[str] | None = None
    last_end = 0
    count = 0
    for match in pattern.finditer(text):
        start, end = match.start(), match.end()
        if not _has_valid_boundaries(text, start, end, check_dotted_digits):
            continue
        if parts is None:
            parts = []
        parts.append(text[last_end:start])
        parts.append(placeholder)
        last_end = end
        count += 1
    if parts is None:
        return text, 0
    parts.append(text[last_end:])
    return "".join(parts), count


def redact_text_python(text: str) -> tuple[str, dict[str, int]]:
    """Redact supported patterns using stdlib `re` with exact boundary parity."""
    stats = empty_stats()
    if not text:
        return text, stats

    current = text
    for key, pattern, placeholder, check_dotted in _COMPILED_RULES:
        current, count = _replace_bounded(current, pattern, placeholder, check_dotted)
        if count:
            stats[key] += count
            stats["total"] += count
    return current, stats


def redact_text_python_opt(text: str) -> tuple[str, dict[str, int]]:
    """Optimized Python redaction using exact C-level literal guards."""
    c_jwt = c_api_key = c_email = c_ipv4 = c_phone = 0
    current = text
    if current:
        if "ey" in current or "ew" in current:
            current, c_jwt = _replace_bounded(current, _RE_JWT, PLACEHOLDER_JWT, False)
        if (
            "sk-" in current
            or "sk_" in current
            or "gh" in current
            or "github_pat_" in current
            or "AKIA" in current
            or "ASIA" in current
        ):
            current, c_api_key = _replace_bounded(
                current, _RE_API_KEY, PLACEHOLDER_API_KEY, False
            )
        if "@" in current:
            current, c_email = _replace_bounded(current, _RE_EMAIL, PLACEHOLDER_EMAIL, False)
        if current.count(".") >= 3:
            current, c_ipv4 = _replace_bounded(current, _RE_IPV4, PLACEHOLDER_IPV4, True)
        if len(current) >= 9 and _HAS_DIGIT(current) is not None:
            current, c_phone = _replace_bounded(current, _RE_PHONE, PLACEHOLDER_PHONE, False)
    return current, {
        "email": c_email,
        "ipv4": c_ipv4,
        "api_key": c_api_key,
        "jwt": c_jwt,
        "phone": c_phone,
        "total": c_email + c_ipv4 + c_api_key + c_jwt + c_phone,
    }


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
    """Original stdlib worker routine shared by 1T and MP baselines."""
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


def _process_lines_chunk_opt(
    args: tuple[list[tuple[int, bytes]], str, int, int, str, str | None],
) -> tuple[bytes, int, list[int]]:
    """Optimized worker using `orjson`, literal guards, and single bytes payload."""
    if orjson is None:
        raise RuntimeError("orjson is required for optimized Python baselines")

    lines, text_field, chunk_size, overlap, mode, id_field = args
    loads = orjson.loads
    dumps = orjson.dumps
    opt_nl = orjson.OPT_APPEND_NEWLINE
    has_digit = _HAS_DIGIT
    replace_bounded = _replace_bounded
    re_jwt, re_api, re_email, re_ipv4, re_phone = (
        _RE_JWT,
        _RE_API_KEY,
        _RE_EMAIL,
        _RE_IPV4,
        _RE_PHONE,
    )
    step = chunk_size - overlap

    out = bytearray()
    chunk_count = 0
    t_email = t_ipv4 = t_api_key = t_jwt = t_phone = 0

    for doc_idx, raw_line in lines:
        obj = loads(raw_line)
        raw_text = obj[text_field]
        if not isinstance(raw_text, str):
            raise ValueError(f"non-string field '{text_field}' at doc {doc_idx}")
        doc_id: Any = obj[id_field] if (id_field is not None and id_field in obj) else doc_idx

        c_email = c_ipv4 = c_api_key = c_jwt = c_phone = 0
        current = raw_text
        if current:
            if "ey" in current or "ew" in current:
                current, c_jwt = replace_bounded(current, re_jwt, PLACEHOLDER_JWT, False)
                t_jwt += c_jwt
            if (
                "sk-" in current
                or "sk_" in current
                or "gh" in current
                or "github_pat_" in current
                or "AKIA" in current
                or "ASIA" in current
            ):
                current, c_api_key = replace_bounded(current, re_api, PLACEHOLDER_API_KEY, False)
                t_api_key += c_api_key
            if "@" in current:
                current, c_email = replace_bounded(current, re_email, PLACEHOLDER_EMAIL, False)
                t_email += c_email
            if current.count(".") >= 3:
                current, c_ipv4 = replace_bounded(current, re_ipv4, PLACEHOLDER_IPV4, True)
                t_ipv4 += c_ipv4
            if len(current) >= 9 and has_digit(current) is not None:
                current, c_phone = replace_bounded(current, re_phone, PLACEHOLDER_PHONE, False)
                t_phone += c_phone
        cleaned = current
        stats = {
            "email": c_email,
            "ipv4": c_ipv4,
            "api_key": c_api_key,
            "jwt": c_jwt,
            "phone": c_phone,
            "total": c_email + c_ipv4 + c_api_key + c_jwt + c_phone,
        }

        if not cleaned.strip():
            continue

        if mode == "chars":
            length = len(cleaned)
            if length <= chunk_size:
                out.extend(
                    dumps(
                        {
                            "doc_id": doc_id,
                            "chunk_index": 0,
                            "total_chunks": 1,
                            "text": cleaned,
                            "redaction_stats": stats,
                        },
                        option=opt_nl,
                    )
                )
                chunk_count += 1
            else:
                total_chunks = (length - chunk_size + step - 1) // step + 1
                start = 0
                cidx = 0
                while start < length:
                    end = start + chunk_size
                    if end > length:
                        end = length
                    out.extend(
                        dumps(
                            {
                                "doc_id": doc_id,
                                "chunk_index": cidx,
                                "total_chunks": total_chunks,
                                "text": cleaned[start:end],
                                "redaction_stats": stats,
                            },
                            option=opt_nl,
                        )
                    )
                    cidx += 1
                    if end == length:
                        break
                    start += step
                chunk_count += total_chunks
        else:
            words = cleaned.split()
            length = len(words)
            if length <= chunk_size:
                total_chunks = 1
                chunks = [" ".join(words)]
            else:
                chunks = []
                start = 0
                while start < length:
                    end = start + chunk_size
                    if end > length:
                        end = length
                    chunks.append(" ".join(words[start:end]))
                    if end == length:
                        break
                    start += step
                total_chunks = len(chunks)
            for cidx, chunk in enumerate(chunks):
                out.extend(
                    dumps(
                        {
                            "doc_id": doc_id,
                            "chunk_index": cidx,
                            "total_chunks": total_chunks,
                            "text": chunk,
                            "redaction_stats": stats,
                        },
                        option=opt_nl,
                    )
                )
            chunk_count += total_chunks

    return bytes(out), chunk_count, [t_email, t_ipv4, t_api_key, t_jwt, t_phone]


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
    """Multi-process streaming JSONL processor using `ProcessPoolExecutor`."""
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


def _stats_from_counts(counts: list[int]) -> dict[str, int]:
    email, ipv4, api_key, jwt, phone = counts
    return {
        "email": email,
        "ipv4": ipv4,
        "api_key": api_key,
        "jwt": jwt,
        "phone": phone,
        "total": email + ipv4 + api_key + jwt + phone,
    }


def process_jsonl_python_opt_single(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
    chunk_size: int = 160,
    overlap: int = 32,
    mode: str = "chars",
    id_field: str | None = None,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Optimized single-threaded Python (`orjson`, literal guards, binary I/O)."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("invalid chunk parameters")
    if mode not in ("chars", "words"):
        raise ValueError(f"unsupported chunk mode '{mode}'")

    start = time.perf_counter()
    bytes_read = 0
    bytes_written = 0
    chunks_written = 0
    doc_index = 0
    totals = [0, 0, 0, 0, 0]
    batch: list[tuple[int, bytes]] = []

    with (
        open(input_path, "rb", buffering=IO_BUFFER_BYTES) as fin,
        open(output_path, "wb", buffering=IO_BUFFER_BYTES) as fout,
    ):
        for raw in fin:
            bytes_read += len(raw)
            stripped = raw.strip()
            if not stripped:
                continue
            batch.append((doc_index, stripped))
            doc_index += 1
            if len(batch) >= batch_size:
                payload, count, st = _process_lines_chunk_opt(
                    (batch, text_field, chunk_size, overlap, mode, id_field)
                )
                fout.write(payload)
                bytes_written += len(payload)
                chunks_written += count
                for i in range(5):
                    totals[i] += st[i]
                batch.clear()

        if batch:
            payload, count, st = _process_lines_chunk_opt(
                (batch, text_field, chunk_size, overlap, mode, id_field)
            )
            fout.write(payload)
            bytes_written += len(payload)
            chunks_written += count
            for i in range(5):
                totals[i] += st[i]

    elapsed = time.perf_counter() - start
    return {
        "documents_processed": doc_index,
        "chunks_written": chunks_written,
        "bytes_read": bytes_read,
        "bytes_written": bytes_written,
        "redaction_stats": _stats_from_counts(totals),
        "elapsed_seconds": elapsed,
    }


def process_jsonl_python_opt_multiprocessing(
    input_path: str | Path,
    output_path: str | Path,
    text_field: str = "text",
    chunk_size: int = 160,
    overlap: int = 32,
    mode: str = "chars",
    id_field: str | None = None,
    batch_size: int = 4096,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Optimized multiprocessing Python (`orjson`, literal guards, bytes IPC)."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("invalid chunk parameters")
    if mode not in ("chars", "words"):
        raise ValueError(f"unsupported chunk mode '{mode}'")

    workers = max_workers or (os.cpu_count() or 1)
    max_in_flight = workers * 2
    start = time.perf_counter()
    bytes_read = 0
    bytes_written = 0
    chunks_written = 0
    doc_index = 0
    totals = [0, 0, 0, 0, 0]
    batch: list[tuple[int, bytes]] = []

    def _drain_one(pending: list[Any], fout: Any) -> None:
        nonlocal bytes_written, chunks_written
        payload, count, st = pending.pop(0).result()
        fout.write(payload)
        bytes_written += len(payload)
        chunks_written += count
        for i in range(5):
            totals[i] += st[i]

    with (
        open(input_path, "rb", buffering=IO_BUFFER_BYTES) as fin,
        open(output_path, "wb", buffering=IO_BUFFER_BYTES) as fout,
        ProcessPoolExecutor(max_workers=workers) as executor,
    ):
        pending: list[Any] = []
        for raw in fin:
            bytes_read += len(raw)
            stripped = raw.strip()
            if not stripped:
                continue
            batch.append((doc_index, stripped))
            doc_index += 1
            if len(batch) >= batch_size:
                pending.append(
                    executor.submit(
                        _process_lines_chunk_opt,
                        (batch, text_field, chunk_size, overlap, mode, id_field),
                    )
                )
                batch = []
                while len(pending) >= max_in_flight:
                    _drain_one(pending, fout)

        if batch:
            pending.append(
                executor.submit(
                    _process_lines_chunk_opt,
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
        "redaction_stats": _stats_from_counts(totals),
        "elapsed_seconds": elapsed,
    }
