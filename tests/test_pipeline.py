"""Tests for `process_batch` and streaming `process_jsonl_file`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rschunk


def test_process_batch_preserves_order_and_metadata() -> None:
    docs = [
        "Contact ops@example.com for onboarding access.",
        "   ",
        "Gateway 192.168.1.42 responded in 12ms. Call (212) 555-0147.",
    ]
    records = rschunk.process_batch(docs, chunk_size=28, overlap=6, mode="chars")
    assert records
    doc0 = [r for r in records if r["doc_id"] == 0]
    doc1 = [r for r in records if r["doc_id"] == 1]
    doc2 = [r for r in records if r["doc_id"] == 2]

    assert len(doc1) == 0
    assert [r["chunk_index"] for r in doc0] == list(range(len(doc0)))
    assert all(r["total_chunks"] == len(doc0) for r in doc0)
    assert doc0[0]["redaction_stats"]["email"] == 1
    assert doc2[0]["redaction_stats"]["ipv4"] == 1
    assert doc2[0]["redaction_stats"]["phone"] == 1
    assert all("ops@example.com" not in r["text"] for r in records)
    assert all("192.168.1.42" not in r["text"] for r in records)


def test_process_jsonl_file_streaming(tmp_path: Path) -> None:
    input_path = tmp_path / "input.jsonl"
    output_path = tmp_path / "output.jsonl"
    rows = [
        {"id": "a1", "body": "Email alice@test.org about host 10.0.0.2.", "meta": {"src": "web"}},
        {"id": "a2", "body": "Clean engineering update with zero secrets.", "meta": {}},
        {"id": "a3", "body": "Support line +1-415-555-0199 is open 24/7.", "meta": {}},
    ]
    with input_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
        fh.write("\n")

    summary = rschunk.process_jsonl_file(
        str(input_path),
        str(output_path),
        "body",
        chunk_size=25,
        overlap=5,
        mode="chars",
        id_field="id",
        batch_size=2,
    )
    assert summary["documents_processed"] == 3
    assert summary["chunks_written"] >= 5
    assert summary["bytes_read"] > 0
    assert summary["bytes_written"] > 0
    assert summary["elapsed_seconds"] >= 0.0
    assert summary["redaction_stats"] == {
        "email": 1,
        "ipv4": 1,
        "api_key": 0,
        "jwt": 0,
        "phone": 1,
        "total": 3,
    }

    written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert len(written) == summary["chunks_written"]
    assert written[0]["doc_id"] == "a1"
    assert written[-1]["doc_id"] == "a3"


def test_process_jsonl_file_missing_file_raises_io_error(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        rschunk.process_jsonl_file(
            str(tmp_path / "does_not_exist.jsonl"),
            str(tmp_path / "out.jsonl"),
            "text",
            100,
            10,
        )


def test_process_jsonl_file_bad_json_raises_value_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"text": "ok"}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        rschunk.process_jsonl_file(str(bad), str(tmp_path / "out.jsonl"), "text", 100, 10)
