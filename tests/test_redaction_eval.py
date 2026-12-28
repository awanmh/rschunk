"""Ensure labeled redaction evaluation meets quality floor and records known limits."""

from __future__ import annotations

from benchmarks.eval_redaction import evaluate


def test_redaction_evaluation_metrics() -> None:
    report = evaluate()
    assert report["micro_average"]["precision"] >= 0.90
    assert report["micro_average"]["recall"] >= 0.90
    assert report["micro_average"]["f1"] >= 0.90
    # Supported exact categories with no lookaround limitations must stay spotless.
    for cat in ("jwt", "api_key", "email"):
        metrics = report["per_category"][cat]
        assert metrics["fp"] == 0
        assert metrics["fn"] == 0
        assert metrics["f1"] == 1.0
