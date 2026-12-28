//! Pure-Rust compute-only microbenchmark separating core redaction/chunking
//! speed from Python FFI binding overhead and filesystem I/O.
//!
//! Run with:
//!   cargo run --release --example bench_core -- data/real_corpus.jsonl [runs]

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

use rayon::prelude::*;
use serde_json::Value;

use _rschunk::chunker::{for_each_char_chunk, validate_chunk_params, ChunkMode};
use _rschunk::pipeline::process_batch;
use _rschunk::redactor::{redact, RedactionStats};

fn main() {
    let args: Vec<String> = env::args().collect();
    let path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("data/real_corpus.jsonl");
    let runs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
    let chunk_size = 160usize;
    let overlap = 32usize;
    validate_chunk_params(chunk_size, overlap).unwrap();

    let file = File::open(path).expect("failed to open input JSONL");
    let reader = BufReader::new(file);
    let mut texts = Vec::with_capacity(120_000);
    let mut total_bytes = 0usize;
    for line in reader.lines() {
        let line = line.expect("failed to read line");
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line).expect("invalid JSON line");
        let t = v["text"].as_str().expect("missing text field").to_owned();
        total_bytes += t.len();
        texts.push(t);
    }

    // Warm up LazyLock regexes and Rayon pool.
    let _ = texts.par_iter().map(|t| redact(t).1.total).sum::<usize>();

    let mut timings = Vec::with_capacity(runs);
    let mut last_chunks = 0usize;
    let mut last_redactions = 0usize;

    for _ in 0..runs {
        let start = Instant::now();
        let (chunks, redactions) = texts
            .par_iter()
            .map(|text| {
                let (cleaned, stats): (_, RedactionStats) = redact(text);
                let s = cleaned.as_ref();
                let mut count = 0usize;
                if !s.trim().is_empty() {
                    for_each_char_chunk(s, chunk_size, overlap, |_| count += 1);
                }
                (count, stats.total)
            })
            .reduce(|| (0usize, 0usize), |a, b| (a.0 + b.0, a.1 + b.1));
        timings.push(start.elapsed().as_secs_f64());
        last_chunks = chunks;
        last_redactions = redactions;
    }

    let mut batch_timings = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        let records = process_batch(&texts, chunk_size, overlap, ChunkMode::Chars).unwrap();
        assert_eq!(records.len(), last_chunks);
        batch_timings.push(start.elapsed().as_secs_f64());
    }

    timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    batch_timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = timings[timings.len() / 2];
    let min = *timings.first().unwrap();
    let max = *timings.last().unwrap();
    let b_median = batch_timings[batch_timings.len() / 2];
    let b_min = *batch_timings.first().unwrap();
    let b_max = *batch_timings.last().unwrap();

    println!(
        "{{\"docs\":{},\"text_bytes\":{},\"chunks\":{},\"redactions\":{},\"runs\":{},\"compute_median_s\":{:.6},\"compute_min_s\":{:.6},\"compute_max_s\":{:.6},\"compute_docs_per_sec\":{:.1},\"compute_text_mb_per_sec\":{:.2},\"rust_batch_median_s\":{:.6},\"rust_batch_min_s\":{:.6},\"rust_batch_max_s\":{:.6},\"rust_batch_docs_per_sec\":{:.1}}}",
        texts.len(),
        total_bytes,
        last_chunks,
        last_redactions,
        runs,
        median,
        min,
        max,
        texts.len() as f64 / median,
        (total_bytes as f64 / (1024.0 * 1024.0)) / median,
        b_median,
        b_min,
        b_max,
        texts.len() as f64 / b_median
    );
}
