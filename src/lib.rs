pub mod chunker;
pub mod error;
pub(crate) mod io_util;
pub(crate) mod jsonl;
pub mod pipeline;
pub mod redactor;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use serde_json::Value;

use crate::chunker::{chunk_text as rust_chunk_text, ChunkMode};
use crate::pipeline::{
    process_batch as rust_process_batch, process_jsonl_file as rust_process_jsonl_file,
    PipelineOptions, DEFAULT_BATCH_SIZE, DEFAULT_MAX_BATCH_BYTES, DEFAULT_MAX_LINE_BYTES,
};
use crate::redactor::{redact as rust_redact, RedactionStats};

/// Strictly extract a non-negative integer (`usize`), rejecting `bool` with `TypeError`
/// and negative integers with `ValueError`.
fn extract_strict_usize(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<usize> {
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "'{name}' must be an int, not bool"
        )));
    }
    let val: i128 = obj.extract()?;
    if val < 0 {
        return Err(PyValueError::new_err(format!(
            "'{name}' must be non-negative, got {val}"
        )));
    }
    usize::try_from(val).map_err(|_| {
        PyValueError::new_err(format!(
            "'{name}' exceeds maximum supported integer size ({})",
            usize::MAX
        ))
    })
}

fn stats_to_pydict(py: Python<'_>, stats: &RedactionStats) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item(intern!(py, "email"), stats.email)?;
    dict.set_item(intern!(py, "ipv4"), stats.ipv4)?;
    dict.set_item(intern!(py, "api_key"), stats.api_key)?;
    dict.set_item(intern!(py, "jwt"), stats.jwt)?;
    dict.set_item(intern!(py, "phone"), stats.phone)?;
    dict.set_item(intern!(py, "total"), stats.total)?;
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

/// Redact supported sensitive patterns from a single string, returning `(sanitized_text, stats)`.
#[pyfunction]
fn redact_text(py: Python<'_>, text: String) -> PyResult<(String, Py<PyDict>)> {
    let (cleaned, stats) = py.detach(|| {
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
    chunk_size: &Bound<'_, PyAny>,
    overlap: &Bound<'_, PyAny>,
    mode: &str,
) -> PyResult<Vec<String>> {
    let chunk_size = extract_strict_usize(chunk_size, "chunk_size")?;
    let overlap = extract_strict_usize(overlap, "overlap")?;
    let parsed_mode = ChunkMode::parse(mode)?;
    let chunks = py.detach(|| rust_chunk_text(&text, chunk_size, overlap, parsed_mode))?;
    Ok(chunks)
}

/// Redact and chunk an in-memory batch of texts in parallel using Rayon.
/// Releases the Python GIL for the compute phase.
#[pyfunction]
#[pyo3(signature = (texts, chunk_size, overlap, mode="chars"))]
fn process_batch(
    py: Python<'_>,
    texts: Vec<String>,
    chunk_size: &Bound<'_, PyAny>,
    overlap: &Bound<'_, PyAny>,
    mode: &str,
) -> PyResult<Py<PyList>> {
    let chunk_size = extract_strict_usize(chunk_size, "chunk_size")?;
    let overlap = extract_strict_usize(overlap, "overlap")?;
    let parsed_mode = ChunkMode::parse(mode)?;
    let records = py.detach(|| rust_process_batch(&texts, chunk_size, overlap, parsed_mode))?;

    let py_records = PyList::empty(py);
    for rec in records {
        let dict = PyDict::new(py);
        dict.set_item(intern!(py, "doc_id"), json_value_to_py(py, &rec.doc_id)?)?;
        dict.set_item(intern!(py, "chunk_index"), rec.chunk_index)?;
        dict.set_item(intern!(py, "total_chunks"), rec.total_chunks)?;
        dict.set_item(intern!(py, "text"), rec.text)?;
        dict.set_item(
            intern!(py, "redaction_stats"),
            stats_to_pydict(py, &rec.redaction_stats)?,
        )?;
        py_records.append(dict)?;
    }

    Ok(py_records.unbind())
}

/// Stream-process a JSONL file to disk with bounded micro-batch memory and Rayon parallelism.
/// Releases the Python GIL for the entire I/O and compute phase.
#[pyfunction]
#[pyo3(signature = (input_path, output_path, text_field, chunk_size, overlap, mode="chars", id_field=None, batch_size=None, max_batch_bytes=None, max_line_bytes=None, fsync=false))]
#[allow(clippy::too_many_arguments)]
fn process_jsonl_file(
    py: Python<'_>,
    input_path: &str,
    output_path: &str,
    text_field: &str,
    chunk_size: &Bound<'_, PyAny>,
    overlap: &Bound<'_, PyAny>,
    mode: &str,
    id_field: Option<&str>,
    batch_size: Option<&Bound<'_, PyAny>>,
    max_batch_bytes: Option<&Bound<'_, PyAny>>,
    max_line_bytes: Option<&Bound<'_, PyAny>>,
    fsync: bool,
) -> PyResult<Py<PyDict>> {
    let chunk_size = extract_strict_usize(chunk_size, "chunk_size")?;
    let overlap = extract_strict_usize(overlap, "overlap")?;
    let batch_size = match batch_size {
        Some(obj) => extract_strict_usize(obj, "batch_size")?,
        None => DEFAULT_BATCH_SIZE,
    };
    let max_batch_bytes = match max_batch_bytes {
        Some(obj) => extract_strict_usize(obj, "max_batch_bytes")?,
        None => DEFAULT_MAX_BATCH_BYTES,
    };
    let max_line_bytes = match max_line_bytes {
        Some(obj) => extract_strict_usize(obj, "max_line_bytes")?,
        None => DEFAULT_MAX_LINE_BYTES,
    };
    let parsed_mode = ChunkMode::parse(mode)?;
    let opts = PipelineOptions {
        text_field,
        id_field,
        chunk_size,
        overlap,
        mode: parsed_mode,
        batch_size,
        max_batch_bytes,
        max_line_bytes,
        fsync,
    };
    let summary = py.detach(|| rust_process_jsonl_file(input_path, output_path, &opts))?;

    let out = PyDict::new(py);
    out.set_item(
        intern!(py, "documents_processed"),
        summary.documents_processed,
    )?;
    out.set_item(intern!(py, "chunks_written"), summary.chunks_written)?;
    out.set_item(intern!(py, "bytes_read"), summary.bytes_read)?;
    out.set_item(intern!(py, "bytes_written"), summary.bytes_written)?;
    out.set_item(
        intern!(py, "redaction_stats"),
        stats_to_pydict(py, &summary.redaction_stats)?,
    )?;
    out.set_item(intern!(py, "elapsed_seconds"), summary.elapsed_seconds)?;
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
