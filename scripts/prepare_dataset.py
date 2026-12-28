"""Download a real public Hugging Face dataset and build `data/real_corpus.jsonl`.

Downloads `fancyzhx/ag_news` (no auth token required, 120,000 real news articles
in the `train` split) and deterministically injects realistic synthetic PII and
secrets into ~15% of documents so redaction workloads reflect real-world prose.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
from pathlib import Path
from typing import Any

EMAIL_LOCAL_PARTS = (
    "alice.chen",
    "bob_ops",
    "security+alerts",
    "priya.nair",
    "m.garcia",
    "oncall-sre",
    "dev.platform",
    "billing.team",
)
EMAIL_DOMAINS = (
    "example.com",
    "acme-corp.io",
    "northwind.example.org",
    "contoso.net",
    "telemetry.example.dev",
)
PHONE_TEMPLATES = (
    "+1-415-555-{last4:04d}",
    "(212) 555-{last4:04d}",
    "650.555.{last4:04d}",
    "+44 20 7946 {last4:04d}",
    "312-555-{last4:04d}",
)
CONTEXT_TEMPLATES = (
    " For follow-up, contact {email} from host {ip}.",
    " Internal escalation: {email}, tel {phone} (gateway {ip}).",
    " Debug note: client {ip} sent token {jwt}; notify {email}.",
    " CI incident trace referenced key {api_key} originated at {ip}.",
    " Support desk {phone} logged access via {api_key} for {email}.",
    " Audit log: {jwt} issued to {email} ({phone}) at {ip}.",
)
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
UPPER_ALNUM = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def _b64url(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _make_fake_api_key(rng: random.Random) -> str:
    kind = rng.randrange(3)
    if kind == 0:
        # Constructed dynamically to avoid tripping static secret scanners.
        prefix = "sk" + "-proj-"
        body = "".join(rng.choices(ALPHABET, k=32))
        return prefix + body
    if kind == 1:
        prefix = "gh" + "p_"
        body = "".join(rng.choices(ALPHABET, k=36))
        return prefix + body
    prefix = "AK" + "IA"
    body = "".join(rng.choices(UPPER_ALNUM, k=16))
    return prefix + body


def _make_fake_jwt(rng: random.Random) -> str:
    header = _b64url({"alg": "HS256", "typ": "JWT"})
    payload = _b64url({"sub": f"user_{rng.randint(1000, 999999)}", "scope": "read:docs"})
    sig_bytes = bytes(rng.getrandbits(8) for _ in range(32))
    sig = base64.urlsafe_b64encode(sig_bytes).decode("ascii").rstrip("=")
    return f"{header}.{payload}.{sig}"


def _make_fake_email(rng: random.Random) -> str:
    local = rng.choice(EMAIL_LOCAL_PARTS)
    domain = rng.choice(EMAIL_DOMAINS)
    if rng.random() < 0.35:
        local = f"{local}{rng.randint(1, 99)}"
    return f"{local}@{domain}"


def _make_fake_ipv4(rng: random.Random) -> str:
    # RFC 5737 TEST-NET ranges and RFC 1918 private ranges.
    block = rng.choice(
        (
            (10, rng.randint(0, 255), rng.randint(0, 255), rng.randint(1, 254)),
            (192, 168, rng.randint(0, 255), rng.randint(1, 254)),
            (198, 51, 100, rng.randint(1, 254)),
            (203, 0, 113, rng.randint(1, 254)),
        )
    )
    return ".".join(str(octet) for octet in block)


def _make_fake_phone(rng: random.Random) -> str:
    template = rng.choice(PHONE_TEMPLATES)
    return template.format(last4=rng.randint(100, 199))


def inject_synthetic_pii(text: str, rng: random.Random) -> str:
    """Append a realistic synthetic PII/secret snippet to `text`."""
    template = rng.choice(CONTEXT_TEMPLATES)
    snippet = template.format(
        email=_make_fake_email(rng),
        ip=_make_fake_ipv4(rng),
        phone=_make_fake_phone(rng),
        api_key=_make_fake_api_key(rng),
        jwt=_make_fake_jwt(rng),
    )
    return text + snippet


def prepare_dataset(
    output_path: Path,
    dataset_name: str,
    split: str,
    num_docs: int,
    pii_rate: float,
    seed: int,
    revision: str | None = "eb185aade064a813bc0b7f42de02595523103ca4",
) -> dict[str, Any]:
    from datasets import load_dataset

    print(f"Loading dataset '{dataset_name}' (split='{split}', revision={revision})...")
    ds = load_dataset(dataset_name, split=split, revision=revision)

    available = len(ds)
    target_docs = min(num_docs, available)
    if target_docs < 100_000 and num_docs >= 100_000:
        raise ValueError(
            f"Dataset '{dataset_name}:{split}' only has {available:,} rows; "
            f"expected at least 100,000."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    injected_count = 0
    total_chars = 0

    with output_path.open("w", encoding="utf-8") as fh:
        for idx in range(target_docs):
            row = ds[idx]
            text = str(row["text"]).strip()
            if rng.random() < pii_rate:
                text = inject_synthetic_pii(text, rng)
                injected_count += 1
            total_chars += len(text)
            record = {
                "id": f"doc-{idx:06d}",
                "label": int(row["label"]),
                "text": text,
            }
            fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            fh.write("\n")

    size_mb = output_path.stat().st_size / (1024 * 1024)
    summary = {
        "dataset": dataset_name,
        "split": split,
        "output_path": str(output_path),
        "documents": target_docs,
        "pii_injected_documents": injected_count,
        "pii_rate_actual": round(injected_count / target_docs, 4),
        "avg_chars_per_doc": round(total_chars / target_docs, 1),
        "file_size_mb": round(size_mb, 2),
        "seed": seed,
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare real JSONL corpus for rschunk benchmarks.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/real_corpus.jsonl"),
        help="Output JSONL file path (default: data/real_corpus.jsonl).",
    )
    parser.add_argument(
        "--dataset",
        default="fancyzhx/ag_news",
        help="Hugging Face dataset identifier (default: fancyzhx/ag_news).",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to export (default: train).",
    )
    parser.add_argument(
        "--num-docs",
        type=int,
        default=120_000,
        help="Maximum number of documents to export (default: 120000).",
    )
    parser.add_argument(
        "--pii-rate",
        type=float,
        default=0.15,
        help="Fraction of documents receiving synthetic PII/secrets (default: 0.15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic PII injection (default: 42).",
    )
    args = parser.parse_args()

    prepare_dataset(
        output_path=args.output,
        dataset_name=args.dataset,
        split=args.split,
        num_docs=args.num_docs,
        pii_rate=args.pii_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
