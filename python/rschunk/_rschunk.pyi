from typing import Any, Literal, TypedDict

__version__: str

ChunkMode = Literal["chars", "words"]

class RedactionStats(TypedDict):
    email: int
    ipv4: int
    api_key: int
    jwt: int
    phone: int
    total: int

class ChunkRecord(TypedDict):
    doc_id: Any
    chunk_index: int
    total_chunks: int
    text: str
    redaction_stats: RedactionStats

class FileProcessSummary(TypedDict):
    documents_processed: int
    chunks_written: int
    bytes_read: int
    bytes_written: int
    redaction_stats: RedactionStats
    elapsed_seconds: float

def redact_text(text: str) -> tuple[str, RedactionStats]: ...
def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
    mode: ChunkMode = "chars",
) -> list[str]: ...
def process_batch(
    texts: list[str],
    chunk_size: int,
    overlap: int,
    mode: ChunkMode = "chars",
) -> list[ChunkRecord]: ...
def process_jsonl_file(
    input_path: str,
    output_path: str,
    text_field: str,
    chunk_size: int,
    overlap: int,
    mode: ChunkMode = "chars",
    id_field: str | None = None,
    batch_size: int = 4096,
    max_batch_bytes: int = 8_388_608,
    max_line_bytes: int = 67_108_864,
    fsync: bool = False,
) -> FileProcessSummary: ...
