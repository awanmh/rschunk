use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::PyErr;
use thiserror::Error;

/// Unified error type for `rschunk` core operations.
#[derive(Debug, Error)]
pub enum RschunkError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("I/O error while accessing '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse error at line {line}: {message}")]
    JsonParse { line: usize, message: String },

    #[error("missing or non-string field '{field}' at line {line}")]
    InvalidField { field: String, line: usize },

    #[error("JSON serialization error: {0}")]
    JsonSerialize(#[from] serde_json::Error),
}

impl From<RschunkError> for PyErr {
    fn from(err: RschunkError) -> Self {
        match err {
            RschunkError::Io { .. } => PyIOError::new_err(err.to_string()),
            RschunkError::InvalidArgument(_)
            | RschunkError::JsonParse { .. }
            | RschunkError::InvalidField { .. }
            | RschunkError::JsonSerialize(_) => PyValueError::new_err(err.to_string()),
        }
    }
}
