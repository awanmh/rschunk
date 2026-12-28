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

/// Visit each character-mode chunk slice of `text` without allocating per-chunk `String`s.
pub fn for_each_char_chunk<'a>(
    text: &'a str,
    chunk_size: usize,
    overlap: usize,
    mut on_chunk: impl FnMut(&'a str),
) {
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

/// Deterministically split `text` into overlapping chunks according to `mode`.
///
/// - Empty or whitespace-only text yields an empty `Vec`.
/// - In `ChunkMode::Chars`, sizes are measured in Unicode scalar values
///   (matching Python `len(str)` and slicing semantics).
/// - In `ChunkMode::Words`, words are split on Unicode whitespace (matching
///   Python `str.split()`) and rejoined with single ASCII spaces.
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
            let mut chunks = Vec::new();
            for_each_char_chunk(text, chunk_size, overlap, |slice| {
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
