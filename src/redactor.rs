use std::borrow::Cow;
use std::sync::LazyLock;

use regex::{Regex, RegexSet};
use serde::Serialize;

/// Standardized redaction placeholders.
pub const PLACEHOLDER_JWT: &str = "[REDACTED_JWT]";
pub const PLACEHOLDER_API_KEY: &str = "[REDACTED_API_KEY]";
pub const PLACEHOLDER_EMAIL: &str = "[REDACTED_EMAIL]";
pub const PLACEHOLDER_IPV4: &str = "[REDACTED_IP]";
pub const PLACEHOLDER_PHONE: &str = "[REDACTED_PHONE]";

/// Ordered regex patterns — more specific structured tokens run first so
/// shorter patterns cannot partially corrupt tokens like JWTs or API keys.
/// Patterns intentionally avoid lookaround and backreferences for guaranteed
/// linear-time Rust `regex` matching and 100% parity with Python `re`.
pub const PATTERN_JWT: &str = r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{16,}";

pub const PATTERN_API_KEY: &str = concat!(
    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}",
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}",
    r"|\bgithub_pat_[A-Za-z0-9_]{22,}",
    r"|\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
);

pub const PATTERN_EMAIL: &str = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b";

pub const PATTERN_IPV4: &str = r"\b(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\b";

pub const PATTERN_PHONE: &str = concat!(
    r"\+[1-9][0-9]{0,2}[-.\s](?:\([0-9]{2,4}\)[-.\s]?|[0-9]{2,4}[-.\s])[0-9]{3,4}[-.\s][0-9]{4}\b",
    r"|\([0-9]{3}\)[-.\s]?[0-9]{3}[-.\s][0-9]{4}\b",
    r"|\b[0-9]{3}[-.\s][0-9]{3}[-.\s][0-9]{4}\b",
);

struct RedactionRule {
    regex: Regex,
    placeholder: &'static str,
}

static PATTERN_SET: LazyLock<RegexSet> = LazyLock::new(|| {
    RegexSet::new([
        PATTERN_JWT,
        PATTERN_API_KEY,
        PATTERN_EMAIL,
        PATTERN_IPV4,
        PATTERN_PHONE,
    ])
    .expect("redaction RegexSet patterns must compile")
});

static RULES: LazyLock<[RedactionRule; 5]> = LazyLock::new(|| {
    [
        RedactionRule {
            regex: Regex::new(PATTERN_JWT).expect("JWT regex must compile"),
            placeholder: PLACEHOLDER_JWT,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_API_KEY).expect("API key regex must compile"),
            placeholder: PLACEHOLDER_API_KEY,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_EMAIL).expect("email regex must compile"),
            placeholder: PLACEHOLDER_EMAIL,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_IPV4).expect("IPv4 regex must compile"),
            placeholder: PLACEHOLDER_IPV4,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_PHONE).expect("phone regex must compile"),
            placeholder: PLACEHOLDER_PHONE,
        },
    ]
});

/// Per-category count of redacted entities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct RedactionStats {
    pub email: usize,
    pub ipv4: usize,
    pub api_key: usize,
    pub jwt: usize,
    pub phone: usize,
    pub total: usize,
}

impl RedactionStats {
    /// Accumulate counts from another `RedactionStats` instance.
    #[inline]
    pub fn add_assign(&mut self, other: &RedactionStats) {
        self.email += other.email;
        self.ipv4 += other.ipv4;
        self.api_key += other.api_key;
        self.jwt += other.jwt;
        self.phone += other.phone;
        self.total += other.total;
    }

    #[inline]
    fn record(&mut self, rule_index: usize, count: usize) {
        match rule_index {
            0 => self.jwt += count,
            1 => self.api_key += count,
            2 => self.email += count,
            3 => self.ipv4 += count,
            4 => self.phone += count,
            _ => unreachable!("rule index out of bounds"),
        }
        self.total += count;
    }
}

/// Replace all matches of `re` in `input` with `replacement`, returning the
/// rewritten string (zero-copy if untouched) and the exact number of matches.
fn replace_and_count<'a>(input: &'a str, re: &Regex, replacement: &str) -> (Cow<'a, str>, usize) {
    let mut iter = re.find_iter(input);
    let Some(first) = iter.next() else {
        return (Cow::Borrowed(input), 0);
    };

    let mut out = String::with_capacity(input.len());
    out.push_str(&input[..first.start()]);
    out.push_str(replacement);
    let mut last_end = first.end();
    let mut count = 1usize;

    for m in iter {
        out.push_str(&input[last_end..m.start()]);
        out.push_str(replacement);
        last_end = m.end();
        count += 1;
    }
    out.push_str(&input[last_end..]);

    (Cow::Owned(out), count)
}

/// Redact PII and secrets from `text` using a single-pass `RegexSet` pre-filter
/// followed by targeted linear-time replacements for matched categories only.
///
/// Clean inputs (no matches) incur zero heap allocations.
pub fn redact(text: &str) -> (Cow<'_, str>, RedactionStats) {
    let mut stats = RedactionStats::default();
    if text.is_empty() {
        return (Cow::Borrowed(text), stats);
    }

    let matches = PATTERN_SET.matches(text);
    if !matches.matched_any() {
        return (Cow::Borrowed(text), stats);
    }

    let rules = &*RULES;
    let mut current: Cow<'_, str> = Cow::Borrowed(text);

    for (idx, rule) in rules.iter().enumerate() {
        if !matches.matched(idx) {
            continue;
        }
        let (replaced, count) = match current {
            Cow::Borrowed(s) => {
                let (next, c) = replace_and_count(s, &rule.regex, rule.placeholder);
                (next, c)
            }
            Cow::Owned(owned) => {
                let (next, c) = replace_and_count(&owned, &rule.regex, rule.placeholder);
                match next {
                    Cow::Borrowed(_) => (Cow::Owned(owned), 0),
                    Cow::Owned(s) => (Cow::Owned(s), c),
                }
            }
        };
        if count > 0 {
            stats.record(idx, count);
        }
        current = replaced;
    }

    (current, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_openai_key() -> String {
        format!("sk-proj-{}", "a1B2c3D4".repeat(4))
    }

    fn fake_github_token() -> String {
        format!("ghp_{}", "x9Y8z7W6".repeat(4))
    }

    fn fake_aws_key() -> String {
        format!("{}IOSFODNN7EXAMPLE", "AKIA")
    }

    fn fake_jwt() -> String {
        // Synthetic base64url segments (header.payload.signature) constructed at runtime.
        let header = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
        let payload = "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IlRlc3QifQ";
        let sig = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        format!("{header}.{payload}.{sig}")
    }

    #[test]
    fn clean_text_borrows_without_changes() {
        let input = "Quarterly revenue rose 12 percent across all regions in 2024.";
        let (out, stats) = redact(input);
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out, input);
        assert_eq!(stats, RedactionStats::default());
    }

    #[test]
    fn empty_text_is_handled() {
        let (out, stats) = redact("");
        assert_eq!(out, "");
        assert_eq!(stats.total, 0);
    }

    #[test]
    fn redacts_emails_preserving_punctuation() {
        let input = "Email alice.smith+ops@sub.example.co.uk, or Bob_99@acme.io.";
        let (out, stats) = redact(input);
        assert_eq!(out, "Email [REDACTED_EMAIL], or [REDACTED_EMAIL].");
        assert_eq!(stats.email, 2);
        assert_eq!(stats.total, 2);
    }

    #[test]
    fn redacts_valid_ipv4_and_rejects_invalid_octets() {
        let input =
            "Host 192.168.10.42 connected to 10.0.0.1:8080; ignore 999.999.1.1 and v1.2.3.4.";
        let (out, stats) = redact(input);
        assert_eq!(
            out,
            "Host [REDACTED_IP] connected to [REDACTED_IP]:8080; ignore 999.999.1.1 and v1.2.3.4."
        );
        assert_eq!(stats.ipv4, 2);
        assert_eq!(stats.total, 2);
    }

    #[test]
    fn redacts_api_keys_all_supported_prefixes() {
        let openai = fake_openai_key();
        let gh = fake_github_token();
        let aws = fake_aws_key();
        let input = format!("keys: {openai} | {gh} | {aws} | task-12345678901234567890");
        let (out, stats) = redact(&input);
        assert_eq!(
            out,
            "keys: [REDACTED_API_KEY] | [REDACTED_API_KEY] | [REDACTED_API_KEY] | task-12345678901234567890"
        );
        assert_eq!(stats.api_key, 3);
        assert_eq!(stats.total, 3);
    }

    #[test]
    fn redacts_jwt_without_corrupting_other_categories() {
        let jwt = fake_jwt();
        let input = format!("Authorization: Bearer {jwt}; contact sec@example.com");
        let (out, stats) = redact(&input);
        assert_eq!(
            out,
            "Authorization: Bearer [REDACTED_JWT]; contact [REDACTED_EMAIL]"
        );
        assert_eq!(stats.jwt, 1);
        assert_eq!(stats.email, 1);
        assert_eq!(stats.total, 2);
    }

    #[test]
    fn redacts_phone_numbers_and_skips_dates_or_ids() {
        let input = "Call +1-415-555-0199, (212) 555-0147, 650.555.0123, or +44 20 7946 0958. \
                     Date 2024-09-12, order 12345-678-9012, score 104-98.";
        let (out, stats) = redact(input);
        assert_eq!(
            out,
            "Call [REDACTED_PHONE], [REDACTED_PHONE], [REDACTED_PHONE], or [REDACTED_PHONE]. \
             Date 2024-09-12, order 12345-678-9012, score 104-98."
        );
        assert_eq!(stats.phone, 4);
        assert_eq!(stats.total, 4);
    }

    #[test]
    fn redacts_all_categories_in_single_document() {
        let input = format!(
            "User dev@corp.org from 203.0.113.7 used {} and {} (tel 415-555-0100).",
            fake_openai_key(),
            fake_jwt()
        );
        let (out, stats) = redact(&input);
        assert_eq!(
            out,
            "User [REDACTED_EMAIL] from [REDACTED_IP] used [REDACTED_API_KEY] and [REDACTED_JWT] (tel [REDACTED_PHONE])."
        );
        assert_eq!(stats.email, 1);
        assert_eq!(stats.ipv4, 1);
        assert_eq!(stats.api_key, 1);
        assert_eq!(stats.jwt, 1);
        assert_eq!(stats.phone, 1);
        assert_eq!(stats.total, 5);
    }
}
