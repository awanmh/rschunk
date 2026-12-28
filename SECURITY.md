# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.1.1` | Yes (latest patch release) |
| `0.1.0` | No — upgrade to `0.1.1` |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please do **not** disclose secrets, exploit payloads, or sensitive data in public GitHub issues.

GitHub private vulnerability reporting is not currently enabled on this repository. To report a security issue safely:

1. Open a minimal public issue on [GitHub Issues](https://github.com/awanmh/rschunk/issues) stating only that you need a private channel to report a security issue (no details, PoC, or affected data).
2. Wait for the maintainer to enable GitHub Private Vulnerability Reporting under the repository's **Security → Advisories** tab so the report can be shared privately.

## Scope and Redaction Limitations

`rschunk` is a high-speed, **pattern-based** pre-filtering engine for structured tokens (JWTs, supported API key prefixes, emails, valid-octet IPv4 addresses, and separated or E.164 international phone numbers).

- It is **not** comprehensive PII detection and does **not** guarantee privacy, anonymization, or regulatory compliance (e.g., GDPR, HIPAA, PCI-DSS).
- Unstructured entities (names, postal addresses, SSNs, credit cards), IPv6 addresses, arbitrary secret formats, non-Latin-domain emails, and unformatted domestic 10-digit phone numbers (without `+`) are out of scope.
- Only `text_field` is redacted in `process_jsonl_file`; `id_field` passes through verbatim.

## Operational Resource Limits

- `process_jsonl_file` enforces `batch_size` (default `4096`), `max_batch_bytes` (default `8 MiB`), `max_line_bytes` (default `64 MiB`), and an aggregate estimated per-batch output budget (`4 × max_batch_bytes`).
- Single oversized or high-amplification lines bypass micro-batch buffering and stream directly to the buffered writer.
- Output files are created via `tempfile::NamedTempFile::new_in` (`O_EXCL`, Unix mode `0600`) and atomically renamed on success, replacing symlinks rather than following them. Default `fsync=False` prioritizes throughput over power-loss durability; pass `fsync=True` when required.
- Note on POSIX pathname checks: path-collision validation cannot eliminate inherent TOCTOU races in shared world-writable directories. Do not direct outputs into untrusted shared directories.
