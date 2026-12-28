pub mod chunker;
pub mod error;
pub mod pipeline;
pub mod redactor;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde_json::Value;

use crate::chunker::{chunk_text as rust_chunk_text, ChunkMode};
use crate::pipeline::{
    process_batch as rust_process_batch, process_jsonl_file as rust_process_jsonl_file,
    DEFAULT_BATCH_SIZE, DEFAULT_MAX_BATCH_BYTES,
};
use crate::redactor::{redact as rust_redact, RedactionStats};

fn stats_to_pydict(py: Python<'_>, stats: &RedactionStats) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("email", stats.email)?;
    dict.set_item("ipv4", stats.ipv4)?;
    dict.set_item("api_key", stats.api_key)?;
    dict.set_item("jwt", stats.jwt)?;
    dict.set_item("phone", stats.phone)?;
    dict.set_item("total", stats.total)?;
    Ok(dict.unbind())
}

fn json_value_to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Err(PyValueError::new_err("unsupported JSON number"))
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(arr) => {
            let items: Vec<Py<PyAny>> = arr
                .iter()
                .map(|v| json_value_to_py(py, v))
                .collect::<PyResult<_>>()?;
            Ok(PyList::new(py, items)?.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

/// Redact PII and secrets from a single string, returning `(sanitized_text, stats)`.
#[pyfunction]
fn redact_text(py: Python<'_>, text: String) -> PyResult<(String, Py<PyDict>)> {
    let (cleaned, stats) = py.allow_threads(|| {
        let (cow, st) = rust_redact(&text);
        (cow.into_owned(), st)
    });
    let stats_dict = stats_to_pydict(py, &stats)?;
    Ok((cleaned, stats_dict))
}

/// Deterministically split text into overlapping chunks by `"chars"` or `"words"`.
#[pyfunction]
#[pyo3(signature = (text, chunk_size, overlap, mode="chars"))]
fn chunk_text(
    py: Python<'_>,
    text: String,
    chunk_size: usize,
    overlap: usize,
    mode: &str,
) -> PyResult<Vec<String>> {
    let parsed_mode = ChunkMode::parse(mode)?;
    let chunks = py.allow_threads(|| rust_chunk_text(&text, chunk_size, overlap, parsed_mode))?;
    Ok(chunks)
}

/// Redact and chunk an in-memory batch of texts in parallel using Rayon.
/// Releases the Python GIL for the entire compute phase.
#[pyfunction]
#[pyo3(signature = (texts, chunk_size, overlap, mode="chars"))]
fn process_batch(
    py: Python<'_>,
    texts: Vec<String>,
    chunk_size: usize,
    overlap: usize,
    mode: &str,
) -> PyResult<Py<PyList>> {
    let parsed_mode = ChunkMode::parse(mode)?;
    let records =
        py.allow_threads(|| rust_process_batch(&texts, chunk_size, overlap, parsed_mode))?;

    let py_records = PyList::empty(py);
    for rec in records {
        let dict = PyDict::new(py);
        dict.set_item("doc_id", json_value_to_py(py, &rec.doc_id)?)?;
        dict.set_item("chunk_index", rec.chunk_index)?;
        dict.set_item("total_chunks", rec.total_chunks)?;
        dict.set_item("text", rec.text)?;
        dict.set_item(
            "redaction_stats",
            stats_to_pydict(py, &rec.redaction_stats)?,
        )?;
        py_records.append(dict)?;
    }

    Ok(py_records.unbind())
}

/// Stream-process a JSONL file to disk with bounded micro-batch memory and Rayon parallelism.
/// Releases the Python GIL for the entire I/O and compute phase.
#[pyfunction]
#[pyo3(signature = (input_path, output_path, text_field, chunk_size, overlap, mode="chars", id_field=None, batch_size=DEFAULT_BATCH_SIZE, max_batch_bytes=DEFAULT_MAX_BATCH_BYTES))]
#[allow(clippy::too_many_arguments)]
fn process_jsonl_file(
    py: Python<'_>,
    input_path: &str,
    output_path: &str,
    text_field: &str,
    chunk_size: usize,
    overlap: usize,
    mode: &str,
    id_field: Option<&str>,
    batch_size: usize,
    max_batch_bytes: usize,
) -> PyResult<Py<PyDict>> {
    let parsed_mode = ChunkMode::parse(mode)?;
    let summary = py.allow_threads(|| {
        rust_process_jsonl_file(
            input_path,
            output_path,
            text_field,
            chunk_size,
            overlap,
            parsed_mode,
            id_field,
            batch_size,
            max_batch_bytes,
        )
    })?;

    let out = PyDict::new(py);
    out.set_item("documents_processed", summary.documents_processed)?;
    out.set_item("chunks_written", summary.chunks_written)?;
    out.set_item("bytes_read", summary.bytes_read)?;
    out.set_item("bytes_written", summary.bytes_written)?;
    out.set_item(
        "redaction_stats",
        stats_to_pydict(py, &summary.redaction_stats)?,
    )?;
    out.set_item("elapsed_seconds", summary.elapsed_seconds)?;
    Ok(out.unbind())
}

/// Native Rust extension module powering `rschunk`.
#[pymodule]
fn _rschunk(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(redact_text, m)?)?;
    m.add_function(wrap_pyfunction!(chunk_text, m)?)?;
    m.add_function(wrap_pyfunction!(process_batch, m)?)?;
    m.add_function(wrap_pyfunction!(process_jsonl_file, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
