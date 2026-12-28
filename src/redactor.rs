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
///
/// Boundaries are enforced explicitly via ASCII-alphanumeric checks in
/// [`replace_bounded`] instead of `\b` so underscore-prefixed secrets
/// (e.g. `aws_AKIA...`, `host_192.168.10.42`, `tel_415-555-0199`) and
/// multi-octet strings (`1.2.3.4.5`) are handled accurately without lookaround.
/// All patterns remain linear-time in Rust `regex` and compatible with Python `re`.
pub const PATTERN_JWT: &str = r"e[yw][A-Za-z0-9_-]{9,}\.e[yw][A-Za-z0-9_-]{9,}\.[A-Za-z0-9_-]{16,}";

pub const PATTERN_API_KEY: &str = concat!(
    r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}",
    r"|sk_(?:live|test)_[A-Za-z0-9]{20,}",
    r"|gh[pousr]_[A-Za-z0-9]{20,}",
    r"|github_pat_[A-Za-z0-9_]{22,}",
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}",
);

pub const PATTERN_EMAIL: &str =
    r"[A-Za-z0-9\u{00C0}-\u{024F}._%+-]+@[A-Za-z0-9\u{00C0}-\u{024F}.-]+\.[A-Za-z]{2,}";

pub const PATTERN_IPV4: &str = r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])";

pub const PATTERN_PHONE: &str = concat!(
    r"\+[1-9][0-9]{0,2}[-.\s](?:\([0-9]{2,4}\)[-.\s]?|[0-9]{2,4}[-.\s])[0-9]{3,4}[-.\s][0-9]{4}",
    r"|\+[1-9][0-9]{7,14}",
    r"|\([0-9]{3}\)[-.\s]?[0-9]{3}[-.\s][0-9]{4}",
    r"|[0-9]{3}[-.\s][0-9]{3}[-.\s][0-9]{4}",
);

const RULE_JWT: usize = 0;
const RULE_API_KEY: usize = 1;
const RULE_EMAIL: usize = 2;
const RULE_IPV4: usize = 3;
const RULE_PHONE: usize = 4;

struct RedactionRule {
    regex: Regex,
    placeholder: &'static str,
    check_dotted_digits: bool,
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
            check_dotted_digits: false,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_API_KEY).expect("API key regex must compile"),
            placeholder: PLACEHOLDER_API_KEY,
            check_dotted_digits: false,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_EMAIL).expect("email regex must compile"),
            placeholder: PLACEHOLDER_EMAIL,
            check_dotted_digits: false,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_IPV4).expect("IPv4 regex must compile"),
            placeholder: PLACEHOLDER_IPV4,
            check_dotted_digits: true,
        },
        RedactionRule {
            regex: Regex::new(PATTERN_PHONE).expect("phone regex must compile"),
            placeholder: PLACEHOLDER_PHONE,
            check_dotted_digits: false,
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
            RULE_JWT => self.jwt += count,
            RULE_API_KEY => self.api_key += count,
            RULE_EMAIL => self.email += count,
            RULE_IPV4 => self.ipv4 += count,
            RULE_PHONE => self.phone += count,
            _ => unreachable!("rule index out of bounds"),
        }
        self.total += count;
    }
}

/// Returns `true` when `[start..end]` sits on non-ASCII-alphanumeric boundaries
/// (allowing `_`, punctuation, whitespace, CJK characters, and string edges).
///
/// For IPv4 (`check_dotted_digits = true`), also rejects candidates immediately
/// preceded by `<digit>.` or followed by `.<digit>` so 5+-octet strings like
/// `1.2.3.4.5` are not partially redacted.
#[inline]
fn has_valid_boundaries(bytes: &[u8], start: usize, end: usize, check_dotted_digits: bool) -> bool {
    if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
        return false;
    }
    if end < bytes.len() && bytes[end].is_ascii_alphanumeric() {
        return false;
    }
    if check_dotted_digits {
        if start >= 2 && bytes[start - 1] == b'.' && bytes[start - 2].is_ascii_digit() {
            return false;
        }
        if end + 1 < bytes.len() && bytes[end] == b'.' && bytes[end + 1].is_ascii_digit() {
            return false;
        }
    }
    true
}

/// Replace all boundary-valid matches of `rule` in `input` with its placeholder,
/// returning a borrowed slice if no match passes boundary checks.
fn replace_bounded<'a>(input: &'a str, rule: &RedactionRule) -> (Cow<'a, str>, usize) {
    let bytes = input.as_bytes();
    let mut out: Option<String> = None;
    let mut last_end = 0usize;
    let mut count = 0usize;

    for m in rule.regex.find_iter(input) {
        if !has_valid_boundaries(bytes, m.start(), m.end(), rule.check_dotted_digits) {
            continue;
        }
        let buf = out.get_or_insert_with(|| String::with_capacity(input.len()));
        buf.push_str(&input[last_end..m.start()]);
        buf.push_str(rule.placeholder);
        last_end = m.end();
        count += 1;
    }

    match out {
        Some(mut buf) => {
            buf.push_str(&input[last_end..]);
            (Cow::Owned(buf), count)
        }
        None => (Cow::Borrowed(input), 0),
    }
}

/// Redact supported patterns from `text` using a single-pass `RegexSet` pre-filter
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
            Cow::Borrowed(s) => replace_bounded(s, rule),
            Cow::Owned(owned) => {
                let (next, c) = replace_bounded(&owned, rule);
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

    fn fake_stripe_key() -> String {
        format!("sk_live_{}", "a1B2c3D4".repeat(4))
    }

    fn fake_github_token() -> String {
        format!("ghp_{}", "x9Y8z7W6".repeat(4))
    }

    fn fake_aws_key() -> String {
        format!("{}IOSFODNN7EXAMPLE", "AKIA")
    }

    fn fake_jwt(payload_b64: &str) -> String {
        let header = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
        let sig = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        format!("{header}.{payload_b64}.{sig}")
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
    fn redacts_emails_preserving_punctuation_and_latin_chars() {
        let input = "Email alice.smith+ops@sub.example.co.uk, müller@bücher.de, or Bob_99@acme.io.";
        let (out, stats) = redact(input);
        assert_eq!(
            out,
            "Email [REDACTED_EMAIL], [REDACTED_EMAIL], or [REDACTED_EMAIL]."
        );
        assert_eq!(stats.email, 3);
        assert_eq!(stats.total, 3);
    }

    #[test]
    fn redacts_email_with_underscore_suffix_and_cjk_prefix() {
        let input = "alice@example.com_suffix メールbob@example.org";
        let (out, stats) = redact(input);
        assert_eq!(out, "[REDACTED_EMAIL]_suffix メール[REDACTED_EMAIL]");
        assert_eq!(stats.email, 2);
    }

    #[test]
    fn redacts_valid_ipv4_and_rejects_invalid_and_multi_octet() {
        let input = "Host 192.168.10.42,10.0.0.1:8080; 192.0.2.1. ignore 999.999.1.1, v1.2.3.4, 1.2.3.4.5, 1.2.3.4.5.6.7.8, 10.0.0.1a.";
        let (out, stats) = redact(input);
        assert_eq!(
            out,
            "Host [REDACTED_IP],[REDACTED_IP]:8080; [REDACTED_IP]. ignore 999.999.1.1, v1.2.3.4, 1.2.3.4.5, 1.2.3.4.5.6.7.8, 10.0.0.1a."
        );
        assert_eq!(stats.ipv4, 3);
        assert_eq!(stats.total, 3);
    }

    #[test]
    fn redacts_underscore_prefixed_secrets_and_pii() {
        let aws = fake_aws_key();
        let sk = fake_openai_key();
        let sk_live = fake_stripe_key();
        let gh = fake_github_token();
        let input = format!(
            "aws_{aws} my_{sk} {sk_live} prod_{gh} host_192.168.10.42 tel_415-555-0199 foo{aws}bar {aws}X"
        );
        let (out, stats) = redact(&input);
        assert_eq!(
            out,
            format!(
                "aws_[REDACTED_API_KEY] my_[REDACTED_API_KEY] [REDACTED_API_KEY] prod_[REDACTED_API_KEY] host_[REDACTED_IP] tel_[REDACTED_PHONE] foo{aws}bar {aws}X"
            )
        );
        assert_eq!(stats.api_key, 4);
        assert_eq!(stats.ipv4, 1);
        assert_eq!(stats.phone, 1);
        assert_eq!(stats.total, 6);
    }

    #[test]
    fn redacts_api_keys_all_supported_prefixes() {
        let openai = fake_openai_key();
        let stripe = fake_stripe_key();
        let gh = fake_github_token();
        let aws = fake_aws_key();
        let input = format!("keys: {openai} | {stripe} | {gh} | {aws} | task-12345678901234567890");
        let (out, stats) = redact(&input);
        assert_eq!(
            out,
            "keys: [REDACTED_API_KEY] | [REDACTED_API_KEY] | [REDACTED_API_KEY] | [REDACTED_API_KEY] | task-12345678901234567890"
        );
        assert_eq!(stats.api_key, 4);
        assert_eq!(stats.total, 4);
    }

    #[test]
    fn redacts_minified_and_non_minified_jwts() {
        let minified = fake_jwt("eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IlRlc3QifQ");
        // Base64url of `{ "sub": "secret_user" }` starts with `eyA`.
        let spaced = fake_jwt("eyAic3ViIjogInNlY3JldF91c2VyIiB9");
        let input = format!("Bearer {minified}; alt {spaced}; contact sec@example.com");
        let (out, stats) = redact(&input);
        assert_eq!(
            out,
            "Bearer [REDACTED_JWT]; alt [REDACTED_JWT]; contact [REDACTED_EMAIL]"
        );
        assert_eq!(stats.jwt, 2);
        assert_eq!(stats.email, 1);
        assert_eq!(stats.total, 3);
    }

    #[test]
    fn redacts_phone_numbers_including_e164_and_skips_dates_or_ids() {
        let input = "Call +1-415-555-0199, (212) 555-0147, 650.555.0123, +44 20 7946 0958, or +6281234567890. \
                     Date 2024-09-12, order 12345-678-9012, score 104-98, short +12345, price +$100.";
        let (out, stats) = redact(input);
        assert_eq!(
            out,
            "Call [REDACTED_PHONE], [REDACTED_PHONE], [REDACTED_PHONE], [REDACTED_PHONE], or [REDACTED_PHONE]. \
             Date 2024-09-12, order 12345-678-9012, score 104-98, short +12345, price +$100."
        );
        assert_eq!(stats.phone, 5);
        assert_eq!(stats.total, 5);
    }

    #[test]
    fn redacts_all_categories_in_single_document() {
        let input = format!(
            "User dev@corp.org from 203.0.113.7 used {} and {} (tel 415-555-0100).",
            fake_openai_key(),
            fake_jwt("eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IlRlc3QifQ")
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
