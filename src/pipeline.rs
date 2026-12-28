use std::borrow::Cow;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::de::{self, DeserializeSeed, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::Serialize;
use serde_json::Value;

use crate::chunker::{chunk_text, for_each_char_chunk, validate_chunk_params, ChunkMode};
use crate::error::RschunkError;
use crate::redactor::{redact, RedactionStats};

/// Default document-count limit per micro-batch for streaming JSONL processing.
/// Bounds peak RAM while keeping Rayon worker threads saturated.
pub const DEFAULT_BATCH_SIZE: usize = 4096;

/// Default byte-size budget (8 MiB) per micro-batch for streaming JSONL processing.
/// Prevents unbounded memory growth when documents are unusually large.
/// A single document exceeding this budget is processed alone as a one-item batch.
pub const DEFAULT_MAX_BATCH_BYTES: usize = 8 * 1024 * 1024;

/// Buffer capacity for streaming file reader and writer (1 MiB).
const IO_BUFFER_BYTES: usize = 1024 * 1024;

/// Retained capacity cap for reusable single-line buffer after an oversized record.
const LINE_BUF_RETAIN_BYTES: usize = 64 * 1024;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Removes a temporary sibling output file if processing fails before commit.
struct TempOutputGuard {
    path: Option<PathBuf>,
}

impl TempOutputGuard {
    fn commit(mut self, target: &Path) -> Result<(), RschunkError> {
        let temp_path = self.path.take().expect("temp output path must exist");
        if let Err(source) = fs::rename(&temp_path, target) {
            let _ = fs::remove_file(&temp_path);
            return Err(RschunkError::Io {
                path: target.display().to_string(),
                source,
            });
        }
        Ok(())
    }
}

impl Drop for TempOutputGuard {
    fn drop(&mut self) {
        if let Some(ref temp_path) = self.path {
            let _ = fs::remove_file(temp_path);
        }
    }
}

fn paths_refer_to_same_file(input_path: &Path, output_path: &Path) -> bool {
    if input_path == output_path {
        return true;
    }
    if let (Ok(in_canon), Ok(out_canon)) =
        (fs::canonicalize(input_path), fs::canonicalize(output_path))
    {
        if in_canon == out_canon {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(in_meta), Ok(out_meta)) = (fs::metadata(input_path), fs::metadata(output_path)) {
            if in_meta.dev() == out_meta.dev() && in_meta.ino() == out_meta.ino() {
                return true;
            }
        }
    }
    false
}

fn open_output_target(output_path: &Path) -> Result<(File, Option<TempOutputGuard>), RschunkError> {
    // Allow writing directly to non-regular special files (e.g. /dev/null, FIFOs).
    if let Ok(meta) = fs::metadata(output_path) {
        if !meta.file_type().is_file() {
            let file = File::create(output_path).map_err(|source| RschunkError::Io {
                path: output_path.display().to_string(),
                source,
            })?;
            return Ok((file, None));
        }
    }

    let parent = match output_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let pid = std::process::id();

    for _ in 0..64 {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_path = parent.join(format!(".rschunk.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(file) => {
                return Ok((
                    file,
                    Some(TempOutputGuard {
                        path: Some(temp_path),
                    }),
                ));
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(source) => {
                return Err(RschunkError::Io {
                    path: output_path.display().to_string(),
                    source,
                });
            }
        }
    }

    Err(RschunkError::Io {
        path: output_path.display().to_string(),
        source: std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary output file",
        ),
    })
}

/// A single sanitized chunk record with document metadata.
#[derive(Debug, Clone, Serialize)]
pub struct ChunkRecord {
    pub doc_id: Value,
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub text: String,
    pub redaction_stats: RedactionStats,
}

/// Borrowed counterpart of [`ChunkRecord`] for zero-copy JSON serialization.
#[derive(Serialize)]
struct ChunkRecordRef<'a> {
    doc_id: &'a Value,
    chunk_index: usize,
    total_chunks: usize,
    text: &'a str,
    redaction_stats: RedactionStats,
}

/// Summary statistics returned by [`process_jsonl_file`].
#[derive(Debug, Clone, Serialize)]
pub struct FileProcessSummary {
    pub documents_processed: usize,
    pub chunks_written: usize,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub redaction_stats: RedactionStats,
    pub elapsed_seconds: f64,
}

/// Process an in-memory batch of texts in parallel using Rayon.
///
/// Output records are strictly ordered by `(doc_id, chunk_index)`.
pub fn process_batch(
    texts: &[String],
    chunk_size: usize,
    overlap: usize,
    mode: ChunkMode,
) -> Result<Vec<ChunkRecord>, RschunkError> {
    validate_chunk_params(chunk_size, overlap)?;

    let per_doc: Result<Vec<Vec<ChunkRecord>>, RschunkError> = texts
        .par_iter()
        .enumerate()
        .map(|(doc_idx, raw_text)| {
            let (cleaned, stats) = redact(raw_text);
            let chunks = chunk_text(&cleaned, chunk_size, overlap, mode)?;
            let total_chunks = chunks.len();
            let records = chunks
                .into_iter()
                .enumerate()
                .map(|(chunk_index, text)| ChunkRecord {
                    doc_id: Value::from(doc_idx),
                    chunk_index,
                    total_chunks,
                    text,
                    redaction_stats: stats,
                })
                .collect();
            Ok(records)
        })
        .collect();

    let nested = per_doc?;
    let total_records: usize = nested.iter().map(Vec::len).sum();
    let mut flattened = Vec::with_capacity(total_records);
    for doc_records in nested {
        flattened.extend(doc_records);
    }
    Ok(flattened)
}

/// Extracted fields from one JSONL object without building a full DOM tree.
struct ExtractedFields<'de> {
    text: Option<Cow<'de, str>>,
    id: Option<Value>,
}

/// Zero-copy `Cow<'de, str>` deserializer (unlike std serde's `Cow` impl,
/// which always allocates `Owned`).
struct BorrowedCowStr<'de>(Cow<'de, str>);

impl<'de> de::Deserialize<'de> for BorrowedCowStr<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct CowVisitor;
        impl<'de> Visitor<'de> for CowVisitor {
            type Value = BorrowedCowStr<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON string")
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(BorrowedCowStr(Cow::Borrowed(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(BorrowedCowStr(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(BorrowedCowStr(Cow::Owned(v)))
            }
        }
        deserializer.deserialize_str(CowVisitor)
    }
}

/// Extracts a string value without allocating on unescaped JSON strings;
/// returns `None` for non-string JSON types.
struct MaybeBorrowedStr;

impl<'de> de::DeserializeSeed<'de> for MaybeBorrowedStr {
    type Value = Option<Cow<'de, str>>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct AnyVisitor;
        impl<'de> Visitor<'de> for AnyVisitor {
            type Value = Option<Cow<'de, str>>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Self::Value, E> {
                Ok(Some(Cow::Borrowed(v)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v.to_owned())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(Some(Cow::Owned(v)))
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(None)
            }

            fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
                d.deserialize_any(self)
            }

            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(None)
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
        }
        deserializer.deserialize_any(AnyVisitor)
    }
}

struct FieldExtractor<'a> {
    text_field: &'a str,
    id_field: Option<&'a str>,
}

impl<'de, 'a> de::DeserializeSeed<'de> for FieldExtractor<'a> {
    type Value = ExtractedFields<'de>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ExtractVisitor<'a> {
            text_field: &'a str,
            id_field: Option<&'a str>,
        }

        impl<'de, 'a> Visitor<'de> for ExtractVisitor<'a> {
            type Value = ExtractedFields<'de>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object")
            }

            fn visit_map<M>(self, mut map: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut text = None;
                let mut id = None;

                while let Some(key) = map.next_key::<BorrowedCowStr<'de>>()? {
                    if key.0.as_ref() == self.text_field {
                        text = map.next_value_seed(MaybeBorrowedStr)?;
                    } else if self.id_field == Some(key.0.as_ref()) {
                        let val: Value = map.next_value()?;
                        id = Some(val);
                    } else {
                        let _: IgnoredAny = map.next_value()?;
                    }
                }

                Ok(ExtractedFields { text, id })
            }
        }

        deserializer.deserialize_map(ExtractVisitor {
            text_field: self.text_field,
            id_field: self.id_field,
        })
    }
}

struct ProcessedLine {
    encoded_chunks: Vec<u8>,
    chunk_count: usize,
    stats: RedactionStats,
}

struct LineConfig<'a> {
    text_field: &'a str,
    id_field: Option<&'a str>,
    chunk_size: usize,
    overlap: usize,
    mode: ChunkMode,
}

#[inline]
fn count_windows(len: usize, chunk_size: usize, overlap: usize) -> usize {
    if len == 0 {
        0
    } else if len <= chunk_size {
        1
    } else {
        (len - chunk_size).div_ceil(chunk_size - overlap) + 1
    }
}

fn process_one_line(
    line_number: usize,
    doc_index: usize,
    raw_line: &str,
    cfg: &LineConfig<'_>,
) -> Result<ProcessedLine, RschunkError> {
    let mut de = serde_json::Deserializer::from_str(raw_line);
    let extracted = FieldExtractor {
        text_field: cfg.text_field,
        id_field: cfg.id_field,
    }
    .deserialize(&mut de)
    .map_err(|err| RschunkError::JsonParse {
        line: line_number,
        message: err.to_string(),
    })?;

    de.end().map_err(|err| RschunkError::JsonParse {
        line: line_number,
        message: err.to_string(),
    })?;

    let raw_text = extracted.text.ok_or_else(|| RschunkError::InvalidField {
        field: cfg.text_field.to_owned(),
        line: line_number,
    })?;

    let doc_id = extracted.id.unwrap_or_else(|| Value::from(doc_index));

    let (cleaned, stats) = redact(raw_text.as_ref());
    let cleaned_ref = cleaned.as_ref();

    let mut encoded_chunks = Vec::with_capacity(cleaned_ref.len() + 256);
    let mut ser_err: Option<serde_json::Error> = None;
    let chunk_count;

    if cleaned_ref.trim().is_empty() {
        chunk_count = 0;
    } else {
        match cfg.mode {
            ChunkMode::Chars => {
                let char_len = if cleaned_ref.is_ascii() {
                    cleaned_ref.len()
                } else {
                    cleaned_ref.chars().count()
                };
                let total_chunks = count_windows(char_len, cfg.chunk_size, cfg.overlap);
                let mut chunk_index = 0usize;
                for_each_char_chunk(cleaned_ref, cfg.chunk_size, cfg.overlap, |slice| {
                    if ser_err.is_some() {
                        return;
                    }
                    let record = ChunkRecordRef {
                        doc_id: &doc_id,
                        chunk_index,
                        total_chunks,
                        text: slice,
                        redaction_stats: stats,
                    };
                    if let Err(err) = serde_json::to_writer(&mut encoded_chunks, &record) {
                        ser_err = Some(err);
                        return;
                    }
                    encoded_chunks.push(b'\n');
                    chunk_index += 1;
                });
                chunk_count = total_chunks;
            }
            ChunkMode::Words => {
                let chunks = chunk_text(cleaned_ref, cfg.chunk_size, cfg.overlap, cfg.mode)?;
                let total_chunks = chunks.len();
                for (chunk_index, text) in chunks.iter().enumerate() {
                    let record = ChunkRecordRef {
                        doc_id: &doc_id,
                        chunk_index,
                        total_chunks,
                        text,
                        redaction_stats: stats,
                    };
                    serde_json::to_writer(&mut encoded_chunks, &record)?;
                    encoded_chunks.push(b'\n');
                }
                chunk_count = total_chunks;
            }
        }
    }

    if let Some(err) = ser_err {
        return Err(err.into());
    }

    Ok(ProcessedLine {
        encoded_chunks,
        chunk_count,
        stats,
    })
}

/// Stream a JSONL file to disk while parallelizing parsing, redaction, chunking,
/// and output serialization across Rayon worker threads in bounded micro-batches.
///
/// Batches flush when either `batch_size` documents or `max_batch_bytes` of raw
/// input bytes is reached. A single document larger than `max_batch_bytes` is
/// processed alone as a one-item batch. Output is written to a sibling temporary
/// file and atomically renamed into place on success so failures never leave
/// partial output at `output_path`.
#[allow(clippy::too_many_arguments)]
pub fn process_jsonl_file(
    input_path: &str,
    output_path: &str,
    text_field: &str,
    chunk_size: usize,
    overlap: usize,
    mode: ChunkMode,
    id_field: Option<&str>,
    batch_size: usize,
    max_batch_bytes: usize,
) -> Result<FileProcessSummary, RschunkError> {
    validate_chunk_params(chunk_size, overlap)?;
    if text_field.is_empty() {
        return Err(RschunkError::InvalidArgument(
            "text_field must be non-empty".to_owned(),
        ));
    }
    if batch_size == 0 {
        return Err(RschunkError::InvalidArgument(
            "batch_size must be greater than 0".to_owned(),
        ));
    }
    if max_batch_bytes == 0 {
        return Err(RschunkError::InvalidArgument(
            "max_batch_bytes must be greater than 0".to_owned(),
        ));
    }

    let in_path = Path::new(input_path);
    let out_path = Path::new(output_path);
    if paths_refer_to_same_file(in_path, out_path) {
        return Err(RschunkError::InvalidArgument(format!(
            "input_path and output_path must not refer to the same file: '{input_path}'"
        )));
    }

    let start = Instant::now();

    let input_file = File::open(in_path).map_err(|source| RschunkError::Io {
        path: input_path.to_owned(),
        source,
    })?;
    let (output_file, temp_guard) = open_output_target(out_path)?;

    let mut reader = BufReader::with_capacity(IO_BUFFER_BYTES, input_file);
    let mut writer = BufWriter::with_capacity(IO_BUFFER_BYTES, output_file);

    // Contiguous reusable arena for the current micro-batch (zero per-line mallocs).
    let initial_arena = batch_size
        .min(8192)
        .saturating_mul(256)
        .min(max_batch_bytes);
    let mut batch_data = String::with_capacity(initial_arena);
    let mut batch_meta: Vec<(usize, usize, usize, usize)> =
        Vec::with_capacity(batch_size.min(8192));
    let mut line_buf = String::new();
    let mut line_number = 0usize;
    let mut doc_index = 0usize;
    let mut bytes_read = 0u64;
    let mut bytes_written = 0u64;
    let mut chunks_written = 0usize;
    let mut total_stats = RedactionStats::default();

    let line_cfg = LineConfig {
        text_field,
        id_field,
        chunk_size,
        overlap,
        mode,
    };

    let flush_batch = |batch_data: &mut String,
                       batch_meta: &mut Vec<(usize, usize, usize, usize)>,
                       writer: &mut BufWriter<File>,
                       chunks_written: &mut usize,
                       bytes_written: &mut u64,
                       total_stats: &mut RedactionStats|
     -> Result<(), RschunkError> {
        if batch_meta.is_empty() {
            return Ok(());
        }

        let buf = batch_data.as_str();
        let results: Result<Vec<ProcessedLine>, RschunkError> = batch_meta
            .par_iter()
            .map(|&(ln, idx, s, e)| process_one_line(ln, idx, &buf[s..e], &line_cfg))
            .collect();

        for processed in results? {
            if !processed.encoded_chunks.is_empty() {
                writer
                    .write_all(&processed.encoded_chunks)
                    .map_err(|source| RschunkError::Io {
                        path: output_path.to_owned(),
                        source,
                    })?;
                *bytes_written += processed.encoded_chunks.len() as u64;
            }
            *chunks_written += processed.chunk_count;
            total_stats.add_assign(&processed.stats);
        }

        batch_data.clear();
        batch_meta.clear();
        if batch_data.capacity() > max_batch_bytes.saturating_mul(2) {
            batch_data.shrink_to(max_batch_bytes);
        }
        Ok(())
    };

    loop {
        line_buf.clear();
        if line_buf.capacity() > max_batch_bytes {
            line_buf.shrink_to(LINE_BUF_RETAIN_BYTES.min(max_batch_bytes));
        }
        let n = reader
            .read_line(&mut line_buf)
            .map_err(|source| RschunkError::Io {
                path: input_path.to_owned(),
                source,
            })?;
        if n == 0 {
            break;
        }
        bytes_read += n as u64;
        line_number += 1;

        if line_buf.trim().is_empty() {
            continue;
        }

        let trimmed = line_buf.trim_end_matches(['\r', '\n']);
        if !batch_meta.is_empty()
            && batch_data.len().saturating_add(trimmed.len()) > max_batch_bytes
        {
            flush_batch(
                &mut batch_data,
                &mut batch_meta,
                &mut writer,
                &mut chunks_written,
                &mut bytes_written,
                &mut total_stats,
            )?;
        }

        let s = batch_data.len();
        batch_data.push_str(trimmed);
        let e = batch_data.len();
        batch_meta.push((line_number, doc_index, s, e));
        doc_index += 1;

        if batch_meta.len() >= batch_size || batch_data.len() >= max_batch_bytes {
            flush_batch(
                &mut batch_data,
                &mut batch_meta,
                &mut writer,
                &mut chunks_written,
                &mut bytes_written,
                &mut total_stats,
            )?;
        }
    }

    flush_batch(
        &mut batch_data,
        &mut batch_meta,
        &mut writer,
        &mut chunks_written,
        &mut bytes_written,
        &mut total_stats,
    )?;

    writer.flush().map_err(|source| RschunkError::Io {
        path: output_path.to_owned(),
        source,
    })?;
    drop(writer);

    if let Some(guard) = temp_guard {
        guard.commit(out_path)?;
    }

    Ok(FileProcessSummary {
        documents_processed: doc_index,
        chunks_written,
        bytes_read,
        bytes_written,
        redaction_stats: total_stats,
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[test]
    fn batch_processing_preserves_order_and_stats() {
        let texts = vec![
            "Contact ops@example.com for details.".to_owned(),
            "Short clean text.".to_owned(),
            "Server 10.0.0.5 is healthy now.".to_owned(),
        ];

        let records = process_batch(&texts, 20, 5, ChunkMode::Chars).unwrap();
        assert_eq!(records.first().unwrap().doc_id, Value::from(0));
        assert_eq!(records.first().unwrap().chunk_index, 0);
        assert_eq!(records.last().unwrap().doc_id, Value::from(2));
        assert!(records.iter().all(|r| !r.text.contains("ops@example.com")));
        assert!(records.iter().all(|r| !r.text.contains("10.0.0.5")));

        let doc0_stats = records[0].redaction_stats;
        assert_eq!(doc0_stats.email, 1);
        assert_eq!(doc0_stats.total, 1);
    }

    #[test]
    fn streaming_jsonl_round_trips_and_skips_blank_lines() {
        let mut input = NamedTempFile::new().unwrap();
        writeln!(
            input,
            r#"{{"id": "d1", "text": "Reach alice@test.org from 192.168.1.5 today.", "extra": 123}}"#
        )
        .unwrap();
        writeln!(input).unwrap();
        writeln!(
            input,
            r#"{{"id": "d2", "text": "Call (415) 555-0199 for urgent support.", "nested": {{"a": [1, 2]}}}}"#
        )
        .unwrap();
        input.flush().unwrap();

        let output = NamedTempFile::new().unwrap();
        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            "text",
            30,
            5,
            ChunkMode::Chars,
            Some("id"),
            1,
            DEFAULT_MAX_BATCH_BYTES,
        )
        .unwrap();

        assert_eq!(summary.documents_processed, 2);
        assert!(summary.chunks_written >= 3);
        assert_eq!(summary.redaction_stats.email, 1);
        assert_eq!(summary.redaction_stats.ipv4, 1);
        assert_eq!(summary.redaction_stats.phone, 1);
        assert_eq!(summary.redaction_stats.total, 3);

        let contents = std::fs::read_to_string(output.path()).unwrap();
        let lines: Vec<Value> = contents
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), summary.chunks_written);
        assert_eq!(lines[0]["doc_id"], "d1");
        assert_eq!(lines.last().unwrap()["doc_id"], "d2");
    }

    #[test]
    fn streaming_jsonl_reports_missing_field() {
        let mut input = NamedTempFile::new().unwrap();
        writeln!(input, r#"{{"wrong_field": "hello"}}"#).unwrap();
        input.flush().unwrap();
        let output = NamedTempFile::new().unwrap();

        let err = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            "text",
            100,
            10,
            ChunkMode::Chars,
            None,
            16,
            DEFAULT_MAX_BATCH_BYTES,
        )
        .unwrap_err();

        assert!(matches!(err, RschunkError::InvalidField { line: 1, .. }));
    }

    #[test]
    fn streaming_jsonl_rejects_same_input_and_output_path() {
        let mut input = NamedTempFile::new().unwrap();
        let original = r#"{"text": "keep me safe alice@example.com"}"#;
        writeln!(input, "{original}").unwrap();
        input.flush().unwrap();
        let path = input.path().to_str().unwrap();

        let err = process_jsonl_file(
            path,
            path,
            "text",
            50,
            5,
            ChunkMode::Chars,
            None,
            16,
            DEFAULT_MAX_BATCH_BYTES,
        )
        .unwrap_err();

        assert!(matches!(err, RschunkError::InvalidArgument(_)));
        assert_eq!(
            std::fs::read_to_string(input.path()).unwrap().trim(),
            original
        );
    }

    #[test]
    fn streaming_jsonl_preserves_target_and_cleans_temp_on_error() {
        let mut input = NamedTempFile::new().unwrap();
        writeln!(input, r#"{{"text": "valid first line"}}"#).unwrap();
        writeln!(input, r#"{{broken json line"#).unwrap();
        input.flush().unwrap();

        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("existing.jsonl");
        std::fs::write(&out_path, "ORIGINAL_CONTENT").unwrap();

        let err = process_jsonl_file(
            input.path().to_str().unwrap(),
            out_path.to_str().unwrap(),
            "text",
            50,
            5,
            ChunkMode::Chars,
            None,
            1,
            DEFAULT_MAX_BATCH_BYTES,
        )
        .unwrap_err();

        assert!(matches!(err, RschunkError::JsonParse { line: 2, .. }));
        assert_eq!(
            std::fs::read_to_string(&out_path).unwrap(),
            "ORIGINAL_CONTENT"
        );
        let leftover: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftover.is_empty(), "temp file leaked: {leftover:?}");
    }

    #[test]
    fn streaming_jsonl_handles_oversized_single_doc_with_tiny_byte_budget() {
        let mut input = NamedTempFile::new().unwrap();
        let long_text = "word ".repeat(200);
        writeln!(input, r#"{{"text": "short one"}}"#).unwrap();
        writeln!(input, r#"{{"text": "{long_text}"}}"#).unwrap();
        writeln!(input, r#"{{"text": "tail doc"}}"#).unwrap();
        input.flush().unwrap();

        let output = NamedTempFile::new().unwrap();
        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            "text",
            100,
            20,
            ChunkMode::Chars,
            None,
            100,
            64,
        )
        .unwrap();

        assert_eq!(summary.documents_processed, 3);
        assert!(summary.chunks_written > 10);
    }

    #[test]
    fn streaming_jsonl_empty_file_succeeds() {
        let input = NamedTempFile::new().unwrap();
        let output = NamedTempFile::new().unwrap();
        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            "text",
            100,
            10,
            ChunkMode::Chars,
            None,
            16,
            DEFAULT_MAX_BATCH_BYTES,
        )
        .unwrap();
        assert_eq!(summary.documents_processed, 0);
        assert_eq!(summary.chunks_written, 0);
        assert_eq!(summary.bytes_written, 0);
    }

    #[test]
    fn rejects_zero_batch_limits() {
        let input = NamedTempFile::new().unwrap();
        let output = NamedTempFile::new().unwrap();
        assert!(matches!(
            process_jsonl_file(
                input.path().to_str().unwrap(),
                output.path().to_str().unwrap(),
                "text",
                100,
                10,
                ChunkMode::Chars,
                None,
                0,
                1024,
            ),
            Err(RschunkError::InvalidArgument(_))
        ));
        assert!(matches!(
            process_jsonl_file(
                input.path().to_str().unwrap(),
                output.path().to_str().unwrap(),
                "text",
                100,
                10,
                ChunkMode::Chars,
                None,
                16,
                0,
            ),
            Err(RschunkError::InvalidArgument(_))
        ));
    }
}
