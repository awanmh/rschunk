"""Deterministic labeled evaluation corpus for rschunk's pattern-based redactor.

Measures TP, FP, FN, Precision, Recall, and F1 per supported category on a
synthetic labeled test suite covering BOTH supported patterns and challenging
negative/boundary cases. Does NOT claim comprehensive real-world PII detection.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import rschunk

CATEGORIES = ("jwt", "api_key", "email", "ipv4", "phone")


def _jwt(sub: str) -> str:
    h = (
        base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
        .decode()
        .rstrip("=")
    )
    p = (
        base64.urlsafe_b64encode(json.dumps({"sub": sub}).encode())
        .decode()
        .rstrip("=")
    )
    return f"{h}.{p}.{'SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV'}"


def _sk(suffix: str) -> str:
    return "sk" + "-" + suffix


def _gh(suffix: str) -> str:
    return "gh" + "p_" + suffix


def _gh_pat(suffix: str) -> str:
    return "github" + "_pat_" + suffix


def _aws(suffix: str) -> str:
    return "AK" + "IA" + suffix


@dataclass(frozen=True)
class LabeledExample:
    text: str
    expected_counts: dict[str, int]
    note: str


def build_labeled_corpus() -> list[LabeledExample]:
    zero = {c: 0 for c in CATEGORIES}

    def counts(**kwargs: int) -> dict[str, int]:
        d = dict(zero)
        d.update(kwargs)
        return d

    return [
        # Emails (positives & negatives)
        LabeledExample("Contact alice.chen@acme-corp.io for onboarding.", counts(email=1), "standard email"),
        LabeledExample("Send alerts to ops+sre@sub.example.co.uk.", counts(email=1), "plus-addressed subdomain"),
        LabeledExample("Two contacts: a@b.co and Bob_99@northwind.example.org!", counts(email=2), "multiple emails"),
        LabeledExample("Handle @rschunk_dev is a social handle, not email.", zero, "twitter-style handle"),
        LabeledExample("No domain extension here: local@localhost", zero, "local address without TLD"),
        # IPv4 (positives & tricky negatives)
        LabeledExample("Client 192.168.10.42 hit 10.0.0.1:8080.", counts(ipv4=2), "private IPv4 + port"),
        LabeledExample("Public TEST-NET 203.0.113.7 and 198.51.100.254.", counts(ipv4=2), "RFC 5737 IPv4"),
        LabeledExample("Boundary 0.0.0.0 and 255.255.255.255.", counts(ipv4=2), "min/max octets"),
        LabeledExample("Invalid octets 999.999.1.1 and 256.0.0.1.", zero, "invalid IPv4 octets"),
        LabeledExample("Version tag v1.2.3.4 released today.", zero, "prefixed version string"),
        LabeledExample("Five-octet ID 1.2.3.4.5 is NOT an IPv4.", zero, "known regex limitation (no lookaround)"),
        # API keys (positives & negatives)
        LabeledExample(f"OpenAI style {_sk('proj-' + 'aB12cD34' * 4)}", counts(api_key=1), "sk-proj key"),
        LabeledExample(f"Classic {_sk('x9Y8z7W6' * 4)}", counts(api_key=1), "sk- key"),
        LabeledExample(f"GitHub PAT {_gh('1234abcd' * 4)}", counts(api_key=1), "ghp_ token"),
        LabeledExample(f"GitHub fine-grained {_gh_pat('A1b2C3d4_ef56Gh78Ij90Kl')}", counts(api_key=1), "github_pat_ token"),
        LabeledExample(f"AWS key {_aws('IOSFODNN7EXAMPLE')}", counts(api_key=1), "AKIA key"),
        LabeledExample(f"Short prefix {_sk('short')} and task-12345678901234567890.", zero, "non-key strings"),
        LabeledExample("Embedded prefix fooAKIAIOSFODNN7EXAMPLEbar.", zero, "word-boundary exclusion"),
        # JWTs (positives & negatives)
        LabeledExample(f"Authorization: Bearer {_jwt('user_1')}", counts(jwt=1), "standard synthetic JWT"),
        LabeledExample(f"Pair {_jwt('a')} and {_jwt('b')}", counts(jwt=2), "two JWTs"),
        LabeledExample("Truncated eyJhbGciOiJIUzI1NiJ9.notajwt", zero, "incomplete JWT"),
        # Phone numbers (positives & negatives)
        LabeledExample("Dial +1-415-555-0199 now.", counts(phone=1), "US E.164 hyphenated"),
        LabeledExample("Office (212) 555-0147 ext 9.", counts(phone=1), "US parenthesized"),
        LabeledExample("Mobile 650.555.0123.", counts(phone=1), "US dotted"),
        LabeledExample("UK desk +44 20 7946 0958.", counts(phone=1), "UK international"),
        LabeledExample("Date 2024-09-12, score 104-98, order 12345-678-9012.", zero, "numeric non-phones"),
        LabeledExample("Unformatted 10-digit number 4155550199 in prose.", counts(phone=1), "unformatted phone (known out-of-scope)"),
        # Mixed multi-category prose
        LabeledExample(
            f"User dev@corp.org from 10.20.30.40 used {_aws('0123456789ABCDEF')} and {_jwt('mix')} tel 312-555-0123.",
            counts(email=1, ipv4=1, api_key=1, jwt=1, phone=1),
            "all five categories in one sentence",
        ),
        LabeledExample("Quarterly earnings grew 14.2% to $4.8 billion in Q3 2024.", zero, "clean financial prose"),
        LabeledExample("Model checkpoint v2.14.0 scored 0.9412 on validation.", zero, "clean ML prose"),
        LabeledExample("See release notes at https://github.com/awanmh/rschunk for details.", zero, "clean URL"),
    ]


def evaluate() -> dict[str, Any]:
    corpus = build_labeled_corpus()
    tp = {c: 0 for c in CATEGORIES}
    fp = {c: 0 for c in CATEGORIES}
    fn = {c: 0 for c in CATEGORIES}
    mismatches: list[dict[str, Any]] = []

    for example in corpus:
        _, stats = rschunk.redact_text(example.text)
        for cat in CATEGORIES:
            exp = example.expected_counts[cat]
            pred = stats[cat]
            matched = min(exp, pred)
            tp[cat] += matched
            if pred > exp:
                fp[cat] += pred - exp
                mismatches.append({"note": example.note, "category": cat, "type": "FP", "expected": exp, "predicted": pred})
            elif exp > pred:
                fn[cat] += exp - pred
                mismatches.append({"note": example.note, "category": cat, "type": "FN", "expected": exp, "predicted": pred})

    per_category: dict[str, dict[str, Any]] = {}
    for cat in CATEGORIES:
        precision = tp[cat] / (tp[cat] + fp[cat]) if (tp[cat] + fp[cat]) else 0.0
        recall = tp[cat] / (tp[cat] + fn[cat]) if (tp[cat] + fn[cat]) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_category[cat] = {
            "tp": tp[cat],
            "fp": fp[cat],
            "fn": fn[cat],
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0

    return {
        "corpus_size": len(corpus),
        "scope_note": (
            "Synthetic labeled evaluation measuring supported pattern-based detection "
            "including two documented hard-case limitations (5-octet IPv4-like strings "
            "and unformatted 10-digit phone numbers). Not a measure of comprehensive "
            "real-world PII detection."
        ),
        "micro_average": {
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "per_category": per_category,
        "known_mismatches": mismatches,
    }


def main() -> None:
    report = evaluate()
    out = Path("benchmarks/redaction_eval.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
