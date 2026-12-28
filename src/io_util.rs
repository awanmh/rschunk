use std::fs::{self, File};
use std::io::{BufRead, BufWriter, Read, Write};
use std::path::Path;

use tempfile::{NamedTempFile, TempPath};

use crate::error::RschunkError;

/// Buffer capacity for streaming file reader and writer (1 MiB).
pub const IO_BUFFER_BYTES: usize = 1024 * 1024;

/// Output destination backed either by a CSPRNG-named temporary file (`0600` on Unix)
/// for atomic replacement, or a direct handle for non-regular special files (e.g. `/dev/null`).
pub struct OutputTarget {
    pub writer: BufWriter<File>,
    temp_path: Option<TempPath>,
    temp_label: String,
    target_label: String,
}

impl OutputTarget {
    /// Flush buffered output, optionally `sync_all()`, close the handle, and atomically
    /// rename the temporary file into `target`.
    ///
    /// On error, any unpersisted `TempPath` is automatically removed on drop.
    pub fn finish(mut self, target: &Path, fsync: bool) -> Result<(), RschunkError> {
        self.writer.flush().map_err(|source| RschunkError::Io {
            path: self.temp_label.clone(),
            source,
        })?;

        let file = self.writer.into_inner().map_err(|err| RschunkError::Io {
            path: self.temp_label.clone(),
            source: err.into_error(),
        })?;

        if fsync {
            file.sync_all().map_err(|source| RschunkError::Io {
                path: self.temp_label.clone(),
                source,
            })?;
        }
        // Explicitly release the file handle before renaming (required on Windows).
        drop(file);

        if let Some(temp_path) = self.temp_path {
            temp_path.persist(target).map_err(|err| RschunkError::Io {
                path: self.target_label,
                source: err.error,
            })?;
        }
        Ok(())
    }

    /// Label used in I/O error messages for writes to the underlying stream.
    #[inline]
    pub fn write_path_label(&self) -> &str {
        &self.temp_label
    }
}

/// Returns `true` when `input_path` and `output_path` resolve to the same file
/// (raw path equality, canonical path equality, or same underlying inode / file ID).
pub fn paths_refer_to_same_file(input_path: &Path, output_path: &Path) -> bool {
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
    same_file::is_same_file(input_path, output_path).unwrap_or(false)
}

/// Open `output_path` for atomic replacement via `tempfile::NamedTempFile::new_in`.
///
/// - Regular files and symlinks use a sibling temporary file created with `O_EXCL`
///   and mode `0600` (on Unix) so failures never leave partial output and symlinks
///   are atomically replaced rather than followed.
/// - Non-regular, non-symlink special files (e.g. `/dev/null`, FIFOs) are opened directly.
pub fn open_output_target(output_path: &Path) -> Result<OutputTarget, RschunkError> {
    let target_label = output_path.display().to_string();

    if let Ok(meta) = fs::symlink_metadata(output_path) {
        let ft = meta.file_type();
        if !ft.is_file() && !ft.is_symlink() {
            let file = File::create(output_path).map_err(|source| RschunkError::Io {
                path: target_label.clone(),
                source,
            })?;
            return Ok(OutputTarget {
                writer: BufWriter::with_capacity(IO_BUFFER_BYTES, file),
                temp_path: None,
                temp_label: target_label.clone(),
                target_label,
            });
        }
    }

    let parent = match output_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };

    let temp = NamedTempFile::new_in(parent).map_err(|source| RschunkError::Io {
        path: parent.display().to_string(),
        source,
    })?;
    let (file, temp_path) = temp.into_parts();
    let temp_label = temp_path.display().to_string();

    Ok(OutputTarget {
        writer: BufWriter::with_capacity(IO_BUFFER_BYTES, file),
        temp_path: Some(temp_path),
        temp_label,
        target_label,
    })
}

/// Read one line from `reader` into `buf` without allowing a single newline-free
/// record to grow unboundedly past `max_line_bytes` (plus trailing `\r\n`).
///
/// Returns raw bytes read (including line terminator), or `0` at EOF.
pub fn read_line_bounded<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    max_line_bytes: usize,
    line_number: usize,
    input_path: &str,
) -> Result<usize, RschunkError> {
    buf.clear();
    // Allow up to 2 extra bytes for `\r\n` terminator before checking content length.
    let limit = (max_line_bytes as u64).saturating_add(2);
    let n = reader
        .by_ref()
        .take(limit)
        .read_line(buf)
        .map_err(|source| RschunkError::Io {
            path: input_path.to_owned(),
            source,
        })?;

    if n == 0 {
        return Ok(0);
    }

    let content_len = buf.trim_end_matches(['\r', '\n']).len();
    if content_len > max_line_bytes {
        return Err(RschunkError::InvalidArgument(format!(
            "line {line_number} exceeds max_line_bytes ({max_line_bytes})"
        )));
    }
    Ok(n)
}
