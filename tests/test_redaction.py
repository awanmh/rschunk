"""Tests for PyO3 PII and secret redaction bindings."""

from __future__ import annotations

import base64
import json

import rschunk


def _fake_openai_key() -> str:
    return "sk" + "-proj-" + ("a1B2c3D4" * 4)


def _fake_github_token() -> str:
    return "gh" + "p_" + ("x9Y8z7W6" * 4)


def _fake_aws_key() -> str:
    return "AK" + "IA" + "IOSFODNN7EXAMPLE"


def _fake_jwt() -> str:
    h = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).decode().rstrip("=")
    p = base64.urlsafe_b64encode(json.dumps({"sub": "u42"}).encode()).decode().rstrip("=")
    s = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    return f"{h}.{p}.{s}"


def test_clean_text_unchanged() -> None:
    src = "Global semiconductor demand remained resilient throughout 2024."
    cleaned, stats = rschunk.redact_text(src)
    assert cleaned == src
    assert stats == {
        "email": 0,
        "ipv4": 0,
        "api_key": 0,
        "jwt": 0,
        "phone": 0,
        "total": 0,
    }


def test_all_categories_redacted() -> None:
    src = (
        f"Owner dev@acme.io ({_fake_aws_key()}, {_fake_openai_key()}, {_fake_github_token()}) "
        f"logged in from 203.0.113.10 with token {_fake_jwt()} and phone +1-415-555-0199."
    )
    cleaned, stats = rschunk.redact_text(src)
    assert "[REDACTED_EMAIL]" in cleaned
    assert cleaned.count("[REDACTED_API_KEY]") == 3
    assert "[REDACTED_IP]" in cleaned
    assert "[REDACTED_JWT]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert stats == {
        "email": 1,
        "ipv4": 1,
        "api_key": 3,
        "jwt": 1,
        "phone": 1,
        "total": 7,
    }


def test_false_positives_avoided() -> None:
    src = "Release v1.2.3.4 on 2024-09-12; invalid IP 999.0.0.1; task-12345678901234567890."
    cleaned, stats = rschunk.redact_text(src)
    assert cleaned == src
    assert stats["total"] == 0
