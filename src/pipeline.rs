use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use serde::de::DeserializeSeed;
use serde::Serialize;
use serde_json::Value;

use crate::chunker::{chunk_text, validate_chunk_params, CharChunkPlan, ChunkMode};
use crate::error::RschunkError;
use crate::io_util::{
    open_output_target, paths_refer_to_same_file, read_line_bounded, IO_BUFFER_BYTES,
};
use crate::jsonl::FieldExtractor;
use crate::redactor::{redact, RedactionStats};

/// Default document-count limit per micro-batch for streaming JSONL processing.
pub const DEFAULT_BATCH_SIZE: usize = 4096;

/// Default byte-size budget (8 MiB) per micro-batch for streaming JSONL processing.
pub const DEFAULT_MAX_BATCH_BYTES: usize = 8 * 1024 * 1024;

/// Multiplier applied to `max_batch_bytes` to derive the aggregate estimated
/// output budget per micro-batch before triggering a flush.
const BATCH_OUTPUT_BUDGET_FACTOR: usize = 4;

/// Default maximum byte length for a single JSONL line (64 MiB, excluding line terminator).
pub const DEFAULT_MAX_LINE_BYTES: usize = 64 * 1024 * 1024;

/// Retained capacity cap for reusable single-line buffer after an oversized record.
const LINE_BUF_RETAIN_BYTES: usize = 64 * 1024;

/// Per-line JSONL wrapper overhead estimate (bytes) used to size buffers and
/// route high-amplification lines directly to the streaming writer.
const CHUNK_WRAPPER_ESTIMATE_BYTES: usize = 128;

/// A single sanitized chunk record with document metadata.
#[derive(Debug, Clone, Serialize)]
pub struct ChunkRecord {
    pub doc_id: Value,
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub text: String,
    pub redaction_stats: RedactionStats,
}

/// Borrowed counterpart of [`ChunkRecord`] for allocation-free chunk serialization.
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

/// Configuration for [`process_jsonl_file`].
#[derive(Debug, Clone, Copy)]
pub struct PipelineOptions<'a> {
    pub text_field: &'a str,
    pub id_field: Option<&'a str>,
    pub chunk_size: usize,
    pub overlap: usize,
    pub mode: ChunkMode,
    pub batch_size: usize,
    pub max_batch_bytes: usize,
    pub max_line_bytes: usize,
    pub fsync: bool,
}

impl<'a> PipelineOptions<'a> {
    pub fn validate(&self) -> Result<(), RschunkError> {
        validate_chunk_params(self.chunk_size, self.overlap)?;
        if self.text_field.is_empty() {
            return Err(RschunkError::InvalidArgument(
                "text_field must be non-empty".to_owned(),
            ));
        }
        if self.batch_size == 0 {
            return Err(RschunkError::InvalidArgument(
                "batch_size must be greater than 0".to_owned(),
            ));
        }
        if self.max_batch_bytes == 0 {
            return Err(RschunkError::InvalidArgument(
                "max_batch_bytes must be greater than 0".to_owned(),
            ));
        }
        if self.max_line_bytes == 0 {
            return Err(RschunkError::InvalidArgument(
                "max_line_bytes must be greater than 0".to_owned(),
            ));
        }
        Ok(())
    }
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

struct ProcessedLine {
    encoded_chunks: Vec<u8>,
    chunk_count: usize,
    stats: RedactionStats,
}

#[inline]
fn write_chunk_record<W: Write>(
    sink: &mut W,
    doc_id: &Value,
    chunk_index: usize,
    total_chunks: usize,
    text: &str,
    stats: RedactionStats,
) -> Result<(), RschunkError> {
    let record = ChunkRecordRef {
        doc_id,
        chunk_index,
        total_chunks,
        text,
        redaction_stats: stats,
    };
    serde_json::to_writer(&mut *sink, &record)?;
    sink.write_all(b"\n").map_err(|source| RschunkError::Io {
        path: "<output>".to_owned(),
        source,
    })?;
    Ok(())
}

/// Counting writer adapter so direct-streaming single-line writes track exact bytes written.
struct CountingWriter<'a, W: Write> {
    inner: &'a mut W,
    written: u64,
    path_label: &'a str,
}

impl<W: Write> Write for CountingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn parse_and_extract<'a>(
    line_number: usize,
    doc_index: usize,
    raw_line: &'a str,
    opts: &PipelineOptions<'_>,
) -> Result<(std::borrow::Cow<'a, str>, Value), RschunkError> {
    let mut de = serde_json::Deserializer::from_str(raw_line);
    let extracted = FieldExtractor {
        text_field: opts.text_field,
        id_field: opts.id_field,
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
        field: opts.text_field.to_owned(),
        line: line_number,
    })?;

    let doc_id = extracted.id.unwrap_or_else(|| Value::from(doc_index));
    Ok((raw_text, doc_id))
}

fn emit_chunks<W: Write>(
    sink: &mut W,
    doc_id: &Value,
    cleaned_ref: &str,
    stats: RedactionStats,
    opts: &PipelineOptions<'_>,
) -> Result<usize, RschunkError> {
    if cleaned_ref.trim().is_empty() {
        return Ok(0);
    }
    match opts.mode {
        ChunkMode::Chars => {
            let plan = CharChunkPlan::new(cleaned_ref, opts.chunk_size, opts.overlap);
            let total_chunks = plan.total_chunks();
            let mut chunk_index = 0usize;
            let mut err_slot: Option<RschunkError> = None;
            plan.for_each(opts.chunk_size, opts.overlap, |slice| {
                if err_slot.is_some() {
                    return;
                }
                if let Err(err) =
                    write_chunk_record(sink, doc_id, chunk_index, total_chunks, slice, stats)
                {
                    err_slot = Some(err);
                    return;
                }
                chunk_index += 1;
            });
            if let Some(err) = err_slot {
                return Err(err);
            }
            Ok(total_chunks)
        }
        ChunkMode::Words => {
            let chunks = chunk_text(cleaned_ref, opts.chunk_size, opts.overlap, opts.mode)?;
            let total_chunks = chunks.len();
            for (chunk_index, text) in chunks.iter().enumerate() {
                write_chunk_record(sink, doc_id, chunk_index, total_chunks, text, stats)?;
            }
            Ok(total_chunks)
        }
    }
}

fn process_one_line(
    line_number: usize,
    doc_index: usize,
    raw_line: &str,
    opts: &PipelineOptions<'_>,
) -> Result<ProcessedLine, RschunkError> {
    let (raw_text, doc_id) = parse_and_extract(line_number, doc_index, raw_line, opts)?;
    let (cleaned, stats) = redact(raw_text.as_ref());
    let cleaned_ref = cleaned.as_ref();

    let est_chunks = if matches!(opts.mode, ChunkMode::Chars) {
        let step = opts.chunk_size - opts.overlap;
        cleaned_ref.len().div_ceil(step).max(1)
    } else {
        1
    };
    let est_cap = cleaned_ref
        .len()
        .saturating_add(est_chunks.saturating_mul(CHUNK_WRAPPER_ESTIMATE_BYTES))
        .min(opts.max_batch_bytes);
    let mut encoded_chunks = Vec::with_capacity(if cleaned_ref.trim().is_empty() {
        0
    } else {
        est_cap
    });

    let chunk_count = emit_chunks(&mut encoded_chunks, &doc_id, cleaned_ref, stats, opts)?;
    Ok(ProcessedLine {
        encoded_chunks,
        chunk_count,
        stats,
    })
}

/// Process a single line by streaming its JSONL chunks directly into the writer,
/// avoiding buffering amplified output (e.g. tiny `chunk_size` with high `overlap`).
fn stream_one_line_direct<W: Write>(
    line_number: usize,
    doc_index: usize,
    raw_line: &str,
    opts: &PipelineOptions<'_>,
    writer: &mut W,
    path_label: &str,
) -> Result<(usize, u64, RedactionStats), RschunkError> {
    let (raw_text, doc_id) = parse_and_extract(line_number, doc_index, raw_line, opts)?;
    let (cleaned, stats) = redact(raw_text.as_ref());
    let mut counting = CountingWriter {
        inner: writer,
        written: 0,
        path_label,
    };
    let chunk_count = emit_chunks(&mut counting, &doc_id, cleaned.as_ref(), stats, opts).map_err(
        |err| match err {
            RschunkError::Io { source, .. } => RschunkError::Io {
                path: counting.path_label.to_owned(),
                source,
            },
            other => other,
        },
    )?;
    Ok((chunk_count, counting.written, stats))
}

/// Estimate worst-case serialized JSONL output bytes for a single raw line.
///
/// Uses raw line byte length as an upper bound on Unicode scalar count and
/// accounts for overlapping sliding-window expansion plus JSON wrapper overhead.
/// Redaction can expand very short matched tokens slightly beyond this estimate.
#[inline]
fn estimate_line_output_bytes(trimmed_len: usize, opts: &PipelineOptions<'_>) -> usize {
    let step = opts.chunk_size - opts.overlap;
    match opts.mode {
        ChunkMode::Chars => {
            let est_chunks = trimmed_len.div_ceil(step).max(1);
            let per_chunk_text = trimmed_len.min(opts.chunk_size);
            est_chunks.saturating_mul(per_chunk_text.saturating_add(CHUNK_WRAPPER_ESTIMATE_BYTES))
        }
        ChunkMode::Words => {
            let est_words = trimmed_len.div_ceil(2);
            let est_chunks = est_words.div_ceil(step).max(1);
            trimmed_len.saturating_add(est_chunks.saturating_mul(CHUNK_WRAPPER_ESTIMATE_BYTES))
        }
    }
}

/// Return true when a single line should bypass micro-batch buffering and stream
/// straight to `BufWriter` to keep peak memory bounded.
#[inline]
fn should_stream_direct(trimmed_len: usize, est_out: usize, opts: &PipelineOptions<'_>) -> bool {
    let max_batch_output_bytes = opts
        .max_batch_bytes
        .saturating_mul(BATCH_OUTPUT_BUDGET_FACTOR);
    if trimmed_len >= opts.max_batch_bytes || est_out >= max_batch_output_bytes {
        return true;
    }
    matches!(opts.mode, ChunkMode::Chars)
        && est_out > 1024 * 1024
        && est_out > trimmed_len.saturating_mul(8)
}

/// Stream a JSONL file to disk while parallelizing parsing, redaction, chunking,
/// and output serialization across Rayon worker threads in bounded micro-batches.
///
/// Safety and resource behavior:
/// - Rejects identical `input_path` and `output_path` (including symlinks and hardlinks).
/// - Writes regular files and symlinks via `tempfile::NamedTempFile::new_in` (`O_EXCL`,
///   mode `0600` on Unix, RAII cleanup on failure) and atomically renames on success;
///   symlink destinations are replaced rather than followed.
/// - Enforces `max_line_bytes`, `batch_size`, `max_batch_bytes`, and an aggregate
///   estimated per-batch output budget (`4 * max_batch_bytes`).
/// - Streams oversized or high-amplification single records directly to `BufWriter`.
/// - Only `text_field` is redacted; `id_field` passes through verbatim.
pub fn process_jsonl_file(
    input_path: &str,
    output_path: &str,
    opts: &PipelineOptions<'_>,
) -> Result<FileProcessSummary, RschunkError> {
    opts.validate()?;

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
    let mut output = open_output_target(out_path)?;
    let write_label = output.write_path_label().to_owned();

    let mut reader = BufReader::with_capacity(IO_BUFFER_BYTES, input_file);

    let initial_arena = opts
        .batch_size
        .min(8192)
        .saturating_mul(256)
        .min(opts.max_batch_bytes);
    let mut batch_data = String::with_capacity(initial_arena);
    let mut batch_meta: Vec<(usize, usize, usize, usize)> =
        Vec::with_capacity(opts.batch_size.min(8192));
    let max_batch_output_bytes = opts
        .max_batch_bytes
        .saturating_mul(BATCH_OUTPUT_BUDGET_FACTOR);
    let mut batch_est_output_bytes = 0usize;
    let mut line_buf = String::new();
    let mut line_number = 0usize;
    let mut doc_index = 0usize;
    let mut bytes_read = 0u64;
    let mut bytes_written = 0u64;
    let mut chunks_written = 0usize;
    let mut total_stats = RedactionStats::default();

    let flush_batch = |batch_data: &mut String,
                       batch_meta: &mut Vec<(usize, usize, usize, usize)>,
                       writer: &mut std::io::BufWriter<File>,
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
            .map(|&(ln, idx, s, e)| process_one_line(ln, idx, &buf[s..e], opts))
            .collect();

        for processed in results? {
            if !processed.encoded_chunks.is_empty() {
                writer
                    .write_all(&processed.encoded_chunks)
                    .map_err(|source| RschunkError::Io {
                        path: write_label.clone(),
                        source,
                    })?;
                *bytes_written += processed.encoded_chunks.len() as u64;
            }
            *chunks_written += processed.chunk_count;
            total_stats.add_assign(&processed.stats);
        }

        batch_data.clear();
        batch_meta.clear();
        if batch_data.capacity() > opts.max_batch_bytes.saturating_mul(2) {
            batch_data.shrink_to(opts.max_batch_bytes);
        }
        Ok(())
    };

    loop {
        if line_buf.capacity() > opts.max_batch_bytes {
            line_buf.shrink_to(LINE_BUF_RETAIN_BYTES.min(opts.max_batch_bytes));
        }
        let n = read_line_bounded(
            &mut reader,
            &mut line_buf,
            opts.max_line_bytes,
            line_number + 1,
            input_path,
        )?;
        if n == 0 {
            break;
        }
        bytes_read += n as u64;
        line_number += 1;

        if line_buf.trim().is_empty() {
            continue;
        }

        let trimmed = line_buf.trim_end_matches(['\r', '\n']);
        let est_out = estimate_line_output_bytes(trimmed.len(), opts);
        if should_stream_direct(trimmed.len(), est_out, opts) {
            flush_batch(
                &mut batch_data,
                &mut batch_meta,
                &mut output.writer,
                &mut chunks_written,
                &mut bytes_written,
                &mut total_stats,
            )?;
            batch_est_output_bytes = 0;
            let (count, written, st) = stream_one_line_direct(
                line_number,
                doc_index,
                trimmed,
                opts,
                &mut output.writer,
                &write_label,
            )?;
            chunks_written += count;
            bytes_written += written;
            total_stats.add_assign(&st);
            doc_index += 1;
            continue;
        }

        if !batch_meta.is_empty()
            && (batch_data.len().saturating_add(trimmed.len()) > opts.max_batch_bytes
                || batch_est_output_bytes.saturating_add(est_out) > max_batch_output_bytes)
        {
            flush_batch(
                &mut batch_data,
                &mut batch_meta,
                &mut output.writer,
                &mut chunks_written,
                &mut bytes_written,
                &mut total_stats,
            )?;
            batch_est_output_bytes = 0;
        }

        let s = batch_data.len();
        batch_data.push_str(trimmed);
        let e = batch_data.len();
        batch_meta.push((line_number, doc_index, s, e));
        batch_est_output_bytes = batch_est_output_bytes.saturating_add(est_out);
        doc_index += 1;

        if batch_meta.len() >= opts.batch_size
            || batch_data.len() >= opts.max_batch_bytes
            || batch_est_output_bytes >= max_batch_output_bytes
        {
            flush_batch(
                &mut batch_data,
                &mut batch_meta,
                &mut output.writer,
                &mut chunks_written,
                &mut bytes_written,
                &mut total_stats,
            )?;
            batch_est_output_bytes = 0;
        }
    }

    flush_batch(
        &mut batch_data,
        &mut batch_meta,
        &mut output.writer,
        &mut chunks_written,
        &mut bytes_written,
        &mut total_stats,
    )?;

    output.finish(out_path, opts.fsync)?;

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

    fn default_opts<'a>(
        text_field: &'a str,
        chunk_size: usize,
        overlap: usize,
    ) -> PipelineOptions<'a> {
        PipelineOptions {
            text_field,
            id_field: None,
            chunk_size,
            overlap,
            mode: ChunkMode::Chars,
            batch_size: DEFAULT_BATCH_SIZE,
            max_batch_bytes: DEFAULT_MAX_BATCH_BYTES,
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
            fsync: false,
        }
    }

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
        let mut opts = default_opts("text", 30, 5);
        opts.id_field = Some("id");
        opts.batch_size = 1;
        opts.fsync = true;

        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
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
        let mut opts = default_opts("text", 100, 10);
        opts.batch_size = 16;

        let err = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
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
        let opts = default_opts("text", 50, 5);

        let err = process_jsonl_file(path, path, &opts).unwrap_err();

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
        let mut opts = default_opts("text", 50, 5);
        opts.batch_size = 1;

        let err = process_jsonl_file(
            input.path().to_str().unwrap(),
            out_path.to_str().unwrap(),
            &opts,
        )
        .unwrap_err();

        assert!(matches!(err, RschunkError::JsonParse { line: 2, .. }));
        assert_eq!(
            std::fs::read_to_string(&out_path).unwrap(),
            "ORIGINAL_CONTENT"
        );
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(Result::ok)
            .collect();
        assert_eq!(entries.len(), 1, "temp file leaked: {entries:?}");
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
        let mut opts = default_opts("text", 100, 20);
        opts.batch_size = 100;
        opts.max_batch_bytes = 64;

        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
        )
        .unwrap();

        assert_eq!(summary.documents_processed, 3);
        assert!(summary.chunks_written > 10);
    }

    #[test]
    fn streaming_jsonl_rejects_line_exceeding_max_line_bytes() {
        let mut input = NamedTempFile::new().unwrap();
        writeln!(input, r#"{{"text": "{}"}}"#, "a".repeat(200)).unwrap();
        input.flush().unwrap();
        let output = NamedTempFile::new().unwrap();
        let mut opts = default_opts("text", 50, 10);
        opts.max_line_bytes = 64;

        let err = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
        )
        .unwrap_err();
        assert!(matches!(err, RschunkError::InvalidArgument(_)));
    }

    #[test]
    fn streaming_jsonl_empty_file_succeeds() {
        let input = NamedTempFile::new().unwrap();
        let output = NamedTempFile::new().unwrap();
        let opts = default_opts("text", 100, 10);
        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
        )
        .unwrap();
        assert_eq!(summary.documents_processed, 0);
        assert_eq!(summary.chunks_written, 0);
        assert_eq!(summary.bytes_written, 0);
    }

    #[test]
    fn rejects_zero_batch_and_line_limits() {
        let input = NamedTempFile::new().unwrap();
        let output = NamedTempFile::new().unwrap();
        let mut opts = default_opts("text", 100, 10);
        opts.batch_size = 0;
        assert!(matches!(
            process_jsonl_file(
                input.path().to_str().unwrap(),
                output.path().to_str().unwrap(),
                &opts,
            ),
            Err(RschunkError::InvalidArgument(_))
        ));

        let mut opts = default_opts("text", 100, 10);
        opts.max_batch_bytes = 0;
        assert!(matches!(
            process_jsonl_file(
                input.path().to_str().unwrap(),
                output.path().to_str().unwrap(),
                &opts,
            ),
            Err(RschunkError::InvalidArgument(_))
        ));

        let mut opts = default_opts("text", 100, 10);
        opts.max_line_bytes = 0;
        assert!(matches!(
            process_jsonl_file(
                input.path().to_str().unwrap(),
                output.path().to_str().unwrap(),
                &opts,
            ),
            Err(RschunkError::InvalidArgument(_))
        ));
    }

    #[test]
    fn amplification_line_streams_directly_with_exact_count() {
        let mut input = NamedTempFile::new().unwrap();
        let body = "x".repeat(20_000);
        writeln!(input, r#"{{"text": "{body}"}}"#).unwrap();
        input.flush().unwrap();
        let output = NamedTempFile::new().unwrap();
        let opts = default_opts("text", 2, 1);
        let line_len = body.len() + 12;
        let est_out = estimate_line_output_bytes(line_len, &opts);
        assert!(should_stream_direct(line_len, est_out, &opts));

        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
        )
        .unwrap();
        assert_eq!(summary.documents_processed, 1);
        assert_eq!(summary.chunks_written, 19_999);
    }

    #[test]
    fn aggregate_output_budget_bounds_batch_of_small_amplifying_lines() {
        let mut input = NamedTempFile::new().unwrap();
        let body = "a".repeat(200);
        let docs = 40usize;
        for _ in 0..docs {
            writeln!(input, r#"{{"text": "{body}"}}"#).unwrap();
        }
        input.flush().unwrap();

        let output = NamedTempFile::new().unwrap();
        let mut opts = default_opts("text", 2, 1);
        opts.batch_size = 4096;
        opts.max_batch_bytes = 32 * 1024;
        let line_len = body.len() + 12;
        let est_out = estimate_line_output_bytes(line_len, &opts);
        // Each line stays under the 1 MiB direct-stream trigger, yet 40 lines exceed 4 * max_batch_bytes.
        assert!(!should_stream_direct(line_len, est_out, &opts));
        assert!(est_out.saturating_mul(docs) > opts.max_batch_bytes * BATCH_OUTPUT_BUDGET_FACTOR);

        let summary = process_jsonl_file(
            input.path().to_str().unwrap(),
            output.path().to_str().unwrap(),
            &opts,
        )
        .unwrap();
        assert_eq!(summary.documents_processed, docs);
        assert_eq!(summary.chunks_written, docs * 199);

        let mut word_opts = default_opts("text", 2, 1);
        word_opts.mode = ChunkMode::Words;
        let word_est = estimate_line_output_bytes(line_len, &word_opts);
        assert!(word_est > line_len);
    }

    #[cfg(unix)]
    #[test]
    fn output_file_permissions_are_owner_only() {
        use std::os::unix::fs::PermissionsExt;

        let mut input = NamedTempFile::new().unwrap();
        writeln!(input, r#"{{"text": "alice@example.com"}}"#).unwrap();
        input.flush().unwrap();

        let dir = tempfile::tempdir().unwrap();
        let out_path = dir.path().join("private_out.jsonl");
        let opts = default_opts("text", 64, 8);
        process_jsonl_file(
            input.path().to_str().unwrap(),
            out_path.to_str().unwrap(),
            &opts,
        )
        .unwrap();

        let mode = std::fs::metadata(&out_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "expected 0600 permissions, got {mode:o}");
    }
}
