use crate::error::RschunkError;

/// Unit used when measuring chunk size and overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkMode {
    Chars,
    Words,
}

impl ChunkMode {
    /// Parse a user-supplied chunking mode string (`"chars"` or `"words"`).
    pub fn parse(mode: &str) -> Result<Self, RschunkError> {
        match mode {
            "chars" => Ok(Self::Chars),
            "words" => Ok(Self::Words),
            other => Err(RschunkError::InvalidArgument(format!(
                "unsupported chunk mode '{other}'; expected 'chars' or 'words'"
            ))),
        }
    }
}

/// Validate chunking parameters before running the pipeline.
pub fn validate_chunk_params(chunk_size: usize, overlap: usize) -> Result<(), RschunkError> {
    if chunk_size == 0 {
        return Err(RschunkError::InvalidArgument(
            "chunk_size must be greater than 0".to_owned(),
        ));
    }
    if overlap >= chunk_size {
        return Err(RschunkError::InvalidArgument(format!(
            "overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})"
        )));
    }
    Ok(())
}

#[inline]
pub fn count_windows(len: usize, chunk_size: usize, overlap: usize) -> usize {
    if len == 0 {
        0
    } else if len <= chunk_size {
        1
    } else {
        (len - chunk_size).div_ceil(chunk_size - overlap) + 1
    }
}

/// Visit each character-mode chunk slice of `text` without allocating per-chunk `String`s.
///
/// Short-circuits in O(1) with zero allocation whenever `text.len() <= chunk_size`
/// (since UTF-8 byte length is always `>=` Unicode scalar count).
pub fn for_each_char_chunk<'a>(
    text: &'a str,
    chunk_size: usize,
    overlap: usize,
    mut on_chunk: impl FnMut(&'a str),
) {
    if text.is_empty() {
        return;
    }
    if text.len() <= chunk_size {
        on_chunk(text);
        return;
    }

    let step = chunk_size - overlap;
    if text.is_ascii() {
        let len = text.len();
        let mut start = 0;
        while start < len {
            let end = start.saturating_add(chunk_size).min(len);
            on_chunk(&text[start..end]);
            if end == len {
                break;
            }
            start += step;
        }
    } else {
        let mut boundaries: Vec<usize> = text.char_indices().map(|(idx, _)| idx).collect();
        let char_len = boundaries.len();
        boundaries.push(text.len());
        let mut start = 0;
        while start < char_len {
            let end = start.saturating_add(chunk_size).min(char_len);
            on_chunk(&text[boundaries[start]..boundaries[end]]);
            if end == char_len {
                break;
            }
            start += step;
        }
    }
}

/// Character-mode chunk representation avoiding double scans on non-ASCII inputs.
pub enum CharChunkPlan<'a> {
    Single(&'a str),
    Ascii {
        text: &'a str,
        total_chunks: usize,
    },
    Unicode {
        text: &'a str,
        boundaries: Vec<usize>,
        total_chunks: usize,
    },
}

impl<'a> CharChunkPlan<'a> {
    /// Build a single-scan chunk plan for a non-blank `text`.
    pub fn new(text: &'a str, chunk_size: usize, overlap: usize) -> Self {
        if text.len() <= chunk_size {
            return Self::Single(text);
        }
        if text.is_ascii() {
            return Self::Ascii {
                text,
                total_chunks: count_windows(text.len(), chunk_size, overlap),
            };
        }
        let mut boundaries: Vec<usize> = text.char_indices().map(|(idx, _)| idx).collect();
        let char_len = boundaries.len();
        boundaries.push(text.len());
        let total_chunks = count_windows(char_len, chunk_size, overlap);
        if total_chunks == 1 {
            return Self::Single(text);
        }
        Self::Unicode {
            text,
            boundaries,
            total_chunks,
        }
    }

    #[inline]
    pub fn total_chunks(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Ascii { total_chunks, .. } | Self::Unicode { total_chunks, .. } => *total_chunks,
        }
    }

    pub fn for_each(&self, chunk_size: usize, overlap: usize, mut on_chunk: impl FnMut(&'a str)) {
        let step = chunk_size - overlap;
        match self {
            Self::Single(s) => on_chunk(s),
            Self::Ascii { text, .. } => {
                let len = text.len();
                let mut start = 0;
                while start < len {
                    let end = start.saturating_add(chunk_size).min(len);
                    on_chunk(&text[start..end]);
                    if end == len {
                        break;
                    }
                    start += step;
                }
            }
            Self::Unicode {
                text, boundaries, ..
            } => {
                let char_len = boundaries.len() - 1;
                let mut start = 0;
                while start < char_len {
                    let end = start.saturating_add(chunk_size).min(char_len);
                    on_chunk(&text[boundaries[start]..boundaries[end]]);
                    if end == char_len {
                        break;
                    }
                    start += step;
                }
            }
        }
    }
}

/// Deterministically split `text` into overlapping chunks according to `mode`.
///
/// - Empty or whitespace-only text yields an empty `Vec`.
/// - In `ChunkMode::Chars`, sizes are measured in Unicode scalar values
///   (matching Python `len(str)` and slicing semantics).
/// - In `ChunkMode::Words`, words are split on Unicode whitespace (`str::split_whitespace`)
///   and rejoined with single ASCII spaces.
/// - Stops once a window reaches the end of the text, avoiding redundant
///   trailing sub-chunks already fully contained in the previous chunk.
pub fn chunk_text(
    text: &str,
    chunk_size: usize,
    overlap: usize,
    mode: ChunkMode,
) -> Result<Vec<String>, RschunkError> {
    validate_chunk_params(chunk_size, overlap)?;

    if text.trim().is_empty() {
        return Ok(Vec::new());
    }

    let step = chunk_size - overlap;

    match mode {
        ChunkMode::Chars => {
            let plan = CharChunkPlan::new(text, chunk_size, overlap);
            let mut chunks = Vec::with_capacity(plan.total_chunks());
            plan.for_each(chunk_size, overlap, |slice| {
                chunks.push(slice.to_owned());
            });
            Ok(chunks)
        }
        ChunkMode::Words => {
            let words: Vec<&str> = text.split_whitespace().collect();
            let len = words.len();
            let mut chunks = Vec::with_capacity(len.div_ceil(step));
            let mut start = 0;
            while start < len {
                let end = start.saturating_add(chunk_size).min(len);
                chunks.push(words[start..end].join(" "));
                if end == len {
                    break;
                }
                start += step;
            }
            Ok(chunks)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_parameters() {
        assert!(chunk_text("hello", 0, 0, ChunkMode::Chars).is_err());
        assert!(chunk_text("hello", 5, 5, ChunkMode::Chars).is_err());
        assert!(chunk_text("hello", 5, 8, ChunkMode::Words).is_err());
        assert!(ChunkMode::parse("tokens").is_err());
    }

    #[test]
    fn empty_and_whitespace_yield_no_chunks() {
        assert!(chunk_text("", 10, 2, ChunkMode::Chars).unwrap().is_empty());
        assert!(chunk_text("   \n\t  ", 10, 2, ChunkMode::Words)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn char_chunking_with_overlap() {
        let chunks = chunk_text("0123456789", 5, 2, ChunkMode::Chars).unwrap();
        assert_eq!(chunks, vec!["01234", "34567", "6789"]);
    }

    #[test]
    fn char_chunking_exact_fit_produces_single_chunk() {
        let chunks = chunk_text("abcde", 5, 2, ChunkMode::Chars).unwrap();
        assert_eq!(chunks, vec!["abcde"]);
    }

    #[test]
    fn char_chunking_zero_overlap() {
        let chunks = chunk_text("0123456789", 4, 0, ChunkMode::Chars).unwrap();
        assert_eq!(chunks, vec!["0123", "4567", "89"]);
    }

    #[test]
    fn char_chunking_handles_multibyte_unicode() {
        let text = "αβγδεζηθ";
        let chunks = chunk_text(text, 4, 1, ChunkMode::Chars).unwrap();
        assert_eq!(chunks, vec!["αβγδ", "δεζη", "ηθ"]);
    }

    #[test]
    fn char_chunking_handles_short_unicode_single_chunk() {
        let text = "🚀🔥✨"; // 12 UTF-8 bytes, 3 chars
        let plan = CharChunkPlan::new(text, 5, 1);
        assert!(matches!(plan, CharChunkPlan::Single(_)));
        assert_eq!(plan.total_chunks(), 1);
    }

    #[test]
    fn char_chunking_handles_emoji_scalar_values() {
        let text = "🚀🔥✨🎯💡";
        let chunks = chunk_text(text, 3, 1, ChunkMode::Chars).unwrap();
        assert_eq!(chunks, vec!["🚀🔥✨", "✨🎯💡"]);
    }

    #[test]
    fn word_chunking_with_overlap_normalizes_whitespace() {
        let text = "one   two\tthree\nfour five six";
        let chunks = chunk_text(text, 3, 1, ChunkMode::Words).unwrap();
        assert_eq!(chunks, vec!["one two three", "three four five", "five six"]);
    }

    #[test]
    fn extreme_chunk_size_does_not_overflow() {
        let ascii = "hello world";
        let unicode = "café 日本語 🚀";
        assert_eq!(
            chunk_text(ascii, usize::MAX, 0, ChunkMode::Chars).unwrap(),
            vec![ascii]
        );
        assert_eq!(
            chunk_text(unicode, usize::MAX, 1, ChunkMode::Chars).unwrap(),
            vec![unicode]
        );
        assert_eq!(
            chunk_text("one two three", usize::MAX, 1, ChunkMode::Words).unwrap(),
            vec!["one two three"]
        );
    }
}
