"""Comprehensive edge-case, security regression, invariance, and concurrency tests."""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import rschunk


def _fake_jwt(sub: str = "u1", spaced: bool = False) -> str:
    h = (
        base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
        .decode()
        .rstrip("=")
    )
    raw_p = f'{{ "sub": "{sub}" }}' if spaced else json.dumps({"sub": sub}, separators=(",", ":"))
    p = base64.urlsafe_b64encode(raw_p.encode()).decode().rstrip("=")
    return f"{h}.{p}.{'A' * 32}"


def test_independent_golden_fixtures_chars_and_words() -> None:
    """Verify exact outputs against hand-computed fixtures (not Python baseline)."""
    assert rschunk.chunk_text("abcdefg", 3, 1, mode="chars") == ["abc", "cde", "efg"]
    assert rschunk.chunk_text("abcdef", 3, 1, mode="chars") == ["abc", "cde", "ef"]
    assert rschunk.chunk_text("a", 1, 0, mode="chars") == ["a"]
    assert rschunk.chunk_text("w1 w2 w3 w4 w5", 2, 1, mode="words") == [
        "w1 w2",
        "w2 w3",
        "w3 w4",
        "w4 w5",
    ]


def test_combining_marks_and_multilingual_unicode() -> None:
    """`chars` mode slices Unicode scalar values identically to Python str indexing."""
    combining = "e\u0301" * 4  # 8 scalar values, 4 visual graphemes
    chunks = rschunk.chunk_text(combining, 3, 1, mode="chars")
    assert chunks == ["e\u0301e", "e\u0301e", "e\u0301e", "e\u0301"]
    assert all(len(c) <= 3 for c in chunks)

    arabic = "مرحبا بالعالم من اختبار"
    cjk = "日本語と中文と한국어テスト"
    devanagari = "नमस्ते दुनिया परीक्षण"
    for sample in (arabic, cjk, devanagari):
        res = rschunk.chunk_text(sample, 5, 2, mode="chars")
        assert res
        assert all(len(c) <= 5 for c in res)
        assert res[0] == sample[:5]
        assert res[-1].endswith(sample[-1])


def test_overlapping_and_adjacent_redaction_rules() -> None:
    jwt = _fake_jwt("overlap-test")
    sk = "sk" + "-proj-" + ("Ab12Cd34" * 4)
    src = f"{jwt}|{sk}|alice@example.org|192.168.1.10|(415) 555-0188"
    cleaned, stats = rschunk.redact_text(src)
    assert cleaned == (
        "[REDACTED_JWT]|[REDACTED_API_KEY]|[REDACTED_EMAIL]|"
        "[REDACTED_IP]|[REDACTED_PHONE]"
    )
    assert stats == {
        "email": 1,
        "ipv4": 1,
        "api_key": 1,
        "jwt": 1,
        "phone": 1,
        "total": 5,
    }


def test_underscore_boundary_and_format_regressions() -> None:
    """Regression suite for F-003 redaction bypasses."""
    aws = "AK" + "IA" + "IOSFODNN7EXAMPLE"
    sk_proj = "sk" + "-proj-" + ("a1B2c3D4" * 4)
    sk_live = "sk" + "_live_" + ("a1B2c3D4" * 4)
    ghp = "gh" + "p_" + ("x9Y8z7W6" * 4)
    jwt_spaced = _fake_jwt("secret_user", spaced=True)

    cases = [
        (f"aws_{aws}", "aws_[REDACTED_API_KEY]"),
        (f"my_{sk_proj}", "my_[REDACTED_API_KEY]"),
        (sk_live, "[REDACTED_API_KEY]"),
        (f"prod_{ghp}", "prod_[REDACTED_API_KEY]"),
        ("host_192.168.10.42", "host_[REDACTED_IP]"),
        ("tel_415-555-0199", "tel_[REDACTED_PHONE]"),
        ("alice@example.com_suffix", "[REDACTED_EMAIL]_suffix"),
        ("müller@bücher.de", "[REDACTED_EMAIL]"),
        ("call +6281234567890", "call [REDACTED_PHONE]"),
        (jwt_spaced, "[REDACTED_JWT]"),
        ("10.0.0.1,10.0.0.2", "[REDACTED_IP],[REDACTED_IP]"),
        ("連絡10.20.30.40 メールbob@example.org", "連絡[REDACTED_IP] メール[REDACTED_EMAIL]"),
        ("1.2.3.4.5", "1.2.3.4.5"),
        ("1.2.3.4.5.6.7.8", "1.2.3.4.5.6.7.8"),
        ("v1.2.3.4", "v1.2.3.4"),
        (f"foo{aws}bar", f"foo{aws}bar"),
    ]
    for src, expected in cases:
        out, _ = rschunk.redact_text(src)
        assert out == expected, f"Failed for {src!r}: got {out!r}, expected {expected!r}"


def test_redaction_idempotence_property() -> None:
    """Redacting an already-redacted string must produce zero further changes."""
    rng = random.Random(12345)
    tokens = [
        "alice@example.com",
        "müller@bücher.de",
        "10.0.0.1",
        "host_203.0.113.42",
        "+1-415-555-0199",
        "+6281234567890",
        "(212) 555-0100",
        "sk" + "-proj-" + ("x1Y2z3W4" * 4),
        "sk" + "_live_" + ("x1Y2z3W4" * 4),
        "gh" + "p_" + ("q9W8e7R6" * 5),
        "aws_" + "AK" + "IA" + "0123456789ABCDEF",
        _fake_jwt("prop", spaced=True),
        "clean-word",
        "2024-09-12",
        "v1.2.3.4",
        "1.2.3.4.5",
    ]
    for _ in range(120):
        doc = " ".join(rng.choices(tokens, k=rng.randint(1, 12)))
        once, stats_once = rschunk.redact_text(doc)
        twice, stats_twice = rschunk.redact_text(once)
        assert twice == once
        assert stats_twice["total"] == 0
        assert stats_once["total"] == sum(
            stats_once[k] for k in ("email", "ipv4", "api_key", "jwt", "phone")
        )


def test_chunking_invariants_property_seeded() -> None:
    """Verify sliding-window invariants across 150 randomized valid configurations."""
    rng = random.Random(2026)
    alphabet = "abcde é日本🚀 \t\n"
    for _ in range(150):
        text = "".join(rng.choices(alphabet, k=rng.randint(0, 120)))
        chunk_size = rng.randint(1, 25)
        overlap = rng.randint(0, chunk_size - 1)
        chunks = rschunk.chunk_text(text, chunk_size, overlap, mode="chars")
        if not text.strip():
            assert chunks == []
            continue
        assert len(chunks) >= 1
        assert all(1 <= len(c) <= chunk_size for c in chunks)
        for prev, curr in zip(chunks, chunks[1:]):
            if overlap > 0:
                assert prev[-overlap:] == curr[:overlap]
        assert chunks[0] == text[:chunk_size]
        assert chunks[-1].endswith(text[-1])


def test_empty_and_whitespace_jsonl_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    out1 = tmp_path / "out1.jsonl"
    s1 = rschunk.process_jsonl_file(str(empty), str(out1), "text", 50, 10)
    assert s1["documents_processed"] == 0
    assert s1["chunks_written"] == 0
    assert out1.read_text(encoding="utf-8") == ""

    ws = tmp_path / "ws.jsonl"
    ws.write_text("\n   \n\t\r\n", encoding="utf-8")
    out2 = tmp_path / "out2.jsonl"
    s2 = rschunk.process_jsonl_file(str(ws), str(out2), "text", 50, 10)
    assert s2["documents_processed"] == 0
    assert s2["chunks_written"] == 0


def test_invalid_field_and_malformed_jsonl_preserve_existing_output(tmp_path: Path) -> None:
    inp = tmp_path / "bad_field.jsonl"
    inp.write_text('{"text": "ok"}\n{"text": 12345}\n', encoding="utf-8")
    out = tmp_path / "target.jsonl"
    out.write_text("KEEP_ME", encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        rschunk.process_jsonl_file(str(inp), str(out), "text", 50, 10)

    assert out.read_text(encoding="utf-8") == "KEEP_ME"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bad_field.jsonl", "target.jsonl"]


def test_parse_errors_do_not_leak_secrets_and_unicode_escape_redacts(tmp_path: Path) -> None:
    canary = "sk" + "-proj-" + "CANARYSECRET123456789012"
    bad = tmp_path / "bad_secret.jsonl"
    bad.write_text('{"text": "' + canary + '" bad}\n', encoding="utf-8")
    out = tmp_path / "out.jsonl"
    with pytest.raises(ValueError) as exc_info:
        rschunk.process_jsonl_file(str(bad), str(out), "text", 100, 10)
    assert "CANARYSECRET" not in str(exc_info.value)

    esc = tmp_path / "esc.jsonl"
    esc.write_text('{"text": "Email alice\\u0040example.com"}\n', encoding="utf-8")
    s = rschunk.process_jsonl_file(str(esc), str(out), "text", 100, 10)
    assert s["redaction_stats"]["email"] == 1
    assert "alice@example.com" not in out.read_text(encoding="utf-8")


def test_invalid_utf8_deep_nesting_and_id_field_passthrough(tmp_path: Path) -> None:
    bad_utf8 = tmp_path / "bad_utf8.jsonl"
    bad_utf8.write_bytes(b'{"text": "\xff\xfe"}\n')
    out = tmp_path / "out.jsonl"
    with pytest.raises(OSError):
        rschunk.process_jsonl_file(str(bad_utf8), str(out), "text", 100, 10)

    deep = tmp_path / "deep.jsonl"
    deep.write_text('{"id": ' + ("[" * 150) + "1" + ("]" * 150) + ', "text": "hi"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="recursion limit"):
        rschunk.process_jsonl_file(str(deep), str(out), "text", 100, 10, id_field="id")

    # Documented behavior: only text_field is redacted; id_field passes through verbatim.
    id_pii = tmp_path / "id_pii.jsonl"
    id_pii.write_text('{"id": "alice@example.com", "text": "alice@example.com"}\n', encoding="utf-8")
    rschunk.process_jsonl_file(str(id_pii), str(out), "text", 100, 10, id_field="id")
    rec = json.loads(out.read_text(encoding="utf-8").strip())
    assert rec["doc_id"] == "alice@example.com"
    assert rec["text"] == "[REDACTED_EMAIL]"


def test_same_input_and_output_path_rejected(tmp_path: Path) -> None:
    path = tmp_path / "same.jsonl"
    original = '{"text": "preserve this alice@example.com"}\n'
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="same file"):
        rschunk.process_jsonl_file(str(path), str(path), "text", 50, 10)

    assert path.read_text(encoding="utf-8") == original


@pytest.mark.skipif(not hasattr(os, "link"), reason="hardlinks unavailable")
def test_hardlink_collision_rejected(tmp_path: Path) -> None:
    src = tmp_path / "src.jsonl"
    link = tmp_path / "link.jsonl"
    original = '{"text": "keep hardlink safe"}\n'
    src.write_text(original, encoding="utf-8")
    os.link(src, link)

    with pytest.raises(ValueError, match="same file"):
        rschunk.process_jsonl_file(str(src), str(link), "text", 50, 10)

    assert src.read_text(encoding="utf-8") == original


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink/mode semantics")
def test_symlink_output_replaced_not_followed_and_mode_0600(tmp_path: Path) -> None:
    inp = tmp_path / "inp.jsonl"
    inp.write_text('{"text": "alice@example.com"}\n', encoding="utf-8")
    victim = tmp_path / "victim.txt"
    victim.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
    link = tmp_path / "out_link.jsonl"
    os.symlink(victim, link)

    rschunk.process_jsonl_file(str(inp), str(link), "text", 64, 8, fsync=True)

    assert victim.read_text(encoding="utf-8") == "DO_NOT_OVERWRITE"
    assert not link.is_symlink()
    mode = stat.S_IMODE(os.stat(link).st_mode)
    assert mode == 0o600


def test_very_long_single_document_and_line_limit(tmp_path: Path) -> None:
    inp = tmp_path / "long.jsonl"
    body = ("telemetry ping from 10.1.2.3 contact ops@example.com. ") * 2500
    inp.write_text(
        json.dumps({"id": "short", "text": "hi"}) + "\n"
        + json.dumps({"id": "long", "text": body}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "long_out.jsonl"
    summary = rschunk.process_jsonl_file(
        str(inp),
        str(out),
        "text",
        chunk_size=256,
        overlap=32,
        id_field="id",
        batch_size=16,
        max_batch_bytes=4096,
    )
    assert summary["documents_processed"] == 2
    assert summary["redaction_stats"]["ipv4"] == 2500
    assert summary["redaction_stats"]["email"] == 2500
    assert summary["chunks_written"] > 500

    with pytest.raises(ValueError, match="max_line_bytes"):
        rschunk.process_jsonl_file(
            str(inp),
            str(tmp_path / "rejected.jsonl"),
            "text",
            chunk_size=256,
            overlap=32,
            max_line_bytes=1024,
        )


def test_invalid_batch_and_type_parameters(tmp_path: Path) -> None:
    inp = tmp_path / "in.jsonl"
    inp.write_text('{"text": "x"}\n', encoding="utf-8")
    out = tmp_path / "out.jsonl"
    with pytest.raises(ValueError, match="batch_size"):
        rschunk.process_jsonl_file(str(inp), str(out), "text", 50, 10, batch_size=0)
    with pytest.raises(ValueError, match="max_batch_bytes"):
        rschunk.process_jsonl_file(str(inp), str(out), "text", 50, 10, max_batch_bytes=0)
    with pytest.raises(ValueError, match="max_line_bytes"):
        rschunk.process_jsonl_file(str(inp), str(out), "text", 50, 10, max_line_bytes=0)
    with pytest.raises(ValueError, match="text_field"):
        rschunk.process_jsonl_file(str(inp), str(out), "", 50, 10)
    with pytest.raises(TypeError, match="bool"):
        rschunk.chunk_text("hi", True, 0)
    with pytest.raises(TypeError, match="bool"):
        rschunk.chunk_text("hi", 5, False)
    with pytest.raises(ValueError, match="non-negative"):
        rschunk.chunk_text("hi", -1, 0)
    with pytest.raises(ValueError, match="non-negative"):
        rschunk.chunk_text("hi", 5, -2)


def test_amplification_line_streams_directly(tmp_path: Path) -> None:
    inp = tmp_path / "amp.jsonl"
    inp.write_text(json.dumps({"text": "a" * 20_000}) + "\n", encoding="utf-8")
    out = tmp_path / "amp_out.jsonl"
    s = rschunk.process_jsonl_file(str(inp), str(out), "text", chunk_size=2, overlap=1)
    assert s["documents_processed"] == 1
    assert s["chunks_written"] == 19_999


def test_small_amplifying_lines_respect_aggregate_batch_output_budget(tmp_path: Path) -> None:
    """Bounded regression test for F-004 batch output amplification."""
    inp = tmp_path / "amp_batch.jsonl"
    line = json.dumps({"text": "z" * 400}) + "\n"
    docs = 64
    inp.write_text(line * docs, encoding="utf-8")
    out = tmp_path / "amp_batch_out.jsonl"
    s = rschunk.process_jsonl_file(
        str(inp),
        str(out),
        "text",
        chunk_size=2,
        overlap=1,
        batch_size=4096,
        max_batch_bytes=32 * 1024,
    )
    assert s["documents_processed"] == docs
    assert s["chunks_written"] == docs * 399
    assert s["bytes_written"] > 0


def test_concurrent_python_calls(tmp_path: Path) -> None:
    inp = tmp_path / "shared.jsonl"
    with inp.open("w", encoding="utf-8") as fh:
        for i in range(400):
            fh.write(json.dumps({"id": i, "text": f"row {i} user{i}@example.org 10.0.0.1"}) + "\n")

    def _run_file(idx: int) -> str:
        out = tmp_path / f"concurrent_{idx}.jsonl"
        rschunk.process_jsonl_file(str(inp), str(out), "text", 40, 8, id_field="id")
        return hashlib.sha256(out.read_bytes()).hexdigest()

    def _run_batch(idx: int) -> int:
        recs = rschunk.process_batch([f"doc {idx} host_192.168.1.1"] * 50, 16, 4)
        return len(recs)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(_run_file, range(8)))
        counts = list(pool.map(_run_batch, range(8)))

    assert len(set(hashes)) == 1
    assert len(set(counts)) == 1 and counts[0] > 0


def test_deterministic_output_across_worker_counts(tmp_path: Path) -> None:
    inp = tmp_path / "det.jsonl"
    with inp.open("w", encoding="utf-8") as fh:
        for i in range(500):
            text = (
                f"Doc {i}: user{i}@example.org at host_192.168.{i % 256}.{(i * 7) % 254 + 1} "
                f"phone +1-415-555-{100 + (i % 900):04d} — café 🚀"
            )
            fh.write(json.dumps({"id": i, "text": text}, ensure_ascii=False) + "\n")

    hashes: dict[str, str] = {}
    for threads in ("1", "4", "8", "20"):
        out = tmp_path / f"out_{threads}.jsonl"
        env = os.environ.copy()
        env["RAYON_NUM_THREADS"] = threads
        code = (
            "import rschunk; "
            f"rschunk.process_jsonl_file({str(inp)!r}, {str(out)!r}, 'text', 48, 12, "
            "mode='chars', id_field='id', batch_size=32)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        hashes[threads] = hashlib.sha256(out.read_bytes()).hexdigest()

    assert len(set(hashes.values())) == 1, f"Non-deterministic output across threads: {hashes}"


def test_extreme_chunk_size_python_binding() -> None:
    sample = "hello world café 🚀"
    assert rschunk.chunk_text(sample, 10**9, 0, mode="chars") == [sample]
    assert rschunk.chunk_text(sample, 10**9, 5, mode="words") == [sample]
