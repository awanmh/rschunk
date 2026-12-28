"""Parity tests guaranteeing exact agreement between Python baseline and Rust."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

import rschunk
from benchmarks.baseline import (
    chunk_text_python,
    process_jsonl_python_single,
    redact_text_python,
)


def _sample_docs() -> list[str]:
    h = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
    p = base64.urlsafe_b64encode(json.dumps({"sub": "9001"}).encode()).decode().rstrip("=")
    jwt = f"{h}.{p}.{'A' * 32}"
    sk = "sk" + "-live-" + ("z9Y8x7W6" * 4)
    gh = "gh" + "p_" + ("1234abcd" * 5)
    aws = "AK" + "IA" + "0123456789ABCDEF"
    return [
        "",
        "   \t\n  ",
        "Plain English news summary with no sensitive data whatsoever.",
        f"Reach ops+team@sub.example.co.uk or call (415) 555-0199 from 198.51.100.7.",
        f"Leaked creds: {sk}, {gh}, {aws}, and JWT {jwt}.",
        "Unicode prose: café résumé naïve — 🚀🔥✨🎯💡 日本語テスト user@example.org 10.20.30.40.",
        "Edge values: 256.0.0.1, 2024-09-12, +44 20 7946 0958, 312-555-0123, v1.2.3.4.",
    ]


@pytest.mark.parametrize("mode", ["chars", "words"])
def test_batch_parity_with_python_baseline(mode: str) -> None:
    docs = _sample_docs()
    chunk_size = 24 if mode == "chars" else 4
    overlap = 6 if mode == "chars" else 1

    expected = []
    for doc_id, text in enumerate(docs):
        cleaned, stats = redact_text_python(text)
        chunks = chunk_text_python(cleaned, chunk_size, overlap, mode)
        for idx, chunk in enumerate(chunks):
            expected.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "text": chunk,
                    "redaction_stats": stats,
                }
            )

    actual = rschunk.process_batch(docs, chunk_size=chunk_size, overlap=overlap, mode=mode)
    assert actual == expected


def test_streaming_jsonl_parity(tmp_path: Path) -> None:
    inp = tmp_path / "corpus.jsonl"
    py_out = tmp_path / "py.jsonl"
    rs_out = tmp_path / "rs.jsonl"

    with inp.open("w", encoding="utf-8") as fh:
        for i, text in enumerate(_sample_docs()):
            fh.write(json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n")

    py_summary = process_jsonl_python_single(inp, py_out, "text", 32, 8, "chars")
    rs_summary = rschunk.process_jsonl_file(str(inp), str(rs_out), "text", 32, 8, "chars")

    assert rs_summary["documents_processed"] == py_summary["documents_processed"]
    assert rs_summary["chunks_written"] == py_summary["chunks_written"]
    assert rs_summary["redaction_stats"] == py_summary["redaction_stats"]

    py_lines = [json.loads(l) for l in py_out.read_text(encoding="utf-8").splitlines()]
    rs_lines = [json.loads(l) for l in rs_out.read_text(encoding="utf-8").splitlines()]
    assert rs_lines == py_lines
