"""Read-side helpers over stored documents: info, text slices, listings.

The database stores chunks, not whole files, so a document's text is its chunks joined in
order. Neighbouring chunks overlap by design, so a few sentences can appear twice.
"""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import psycopg

CHUNK_SEPARATOR = '\n\n'


@dataclass(frozen=True)
class DocumentInfo:
    id: UUID
    title: str
    source_type: str
    filename: str | None
    tags: list[str]
    created_at: datetime
    chunks: int
    injection_flag: bool


@dataclass(frozen=True)
class DocumentSlice:
    info: DocumentInfo
    text: str
    offset: int
    next_offset: int | None  # None when the slice reaches the end
    total_chars: int


_INFO_SELECT = """
    SELECT d.id, d.title, d.source_type, d.filename, d.tags, d.created_at,
           (SELECT count(*) FROM chunks c WHERE c.document_id = d.id) AS chunks,
           COALESCE((d.metadata ->> 'injection_flag')::boolean, false) AS injection_flag
    FROM documents d
"""


def parse_document_id(value: str) -> UUID:
    try:
        return UUID(value.strip())
    except ValueError as exc:
        raise ValueError(f'{value!r} is not a valid document id (expected a UUID)') from exc


def get_document_info(conn: psycopg.Connection, document_id: UUID) -> DocumentInfo:
    row = conn.execute(_INFO_SELECT + ' WHERE d.id = %s', (document_id,)).fetchone()
    if row is None:
        raise LookupError(f'No document with id {document_id}')
    return DocumentInfo(*row)


def get_document_slice(
    conn: psycopg.Connection, document_id: UUID, offset: int = 0, limit_chars: int = 4000
) -> DocumentSlice:
    """A slice of the document text, `limit_chars` long, starting at character `offset`."""
    if offset < 0 or limit_chars < 1:
        raise ValueError('offset must be >= 0 and limit_chars must be >= 1')
    info = get_document_info(conn, document_id)
    row = conn.execute(
        """
        WITH body AS (
          SELECT string_agg(content, %(sep)s ORDER BY ordinal) AS text
          FROM chunks WHERE document_id = %(id)s
        )
        SELECT COALESCE(substr(text, %(start)s, %(limit)s), ''), COALESCE(length(text), 0)
        FROM body
        """,
        {'sep': CHUNK_SEPARATOR, 'id': document_id, 'start': offset + 1, 'limit': limit_chars},
    ).fetchone()
    text, total = row
    end = offset + len(text)
    return DocumentSlice(info, text, offset, end if end < total else None, total)


def list_sources(
    conn: psycopg.Connection,
    source_type: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[DocumentInfo], int]:
    """Documents newest first, plus the total count that matches the filter."""
    if limit < 1 or offset < 0:
        raise ValueError('limit must be >= 1 and offset must be >= 0')
    params = {'source_type': source_type, 'limit': limit, 'offset': offset}
    rows = conn.execute(
        _INFO_SELECT
        + """
        WHERE (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s::text)
        ORDER BY d.created_at DESC, d.title
        LIMIT %(limit)s OFFSET %(offset)s
        """,
        params,
    ).fetchall()
    total = conn.execute(
        'SELECT count(*) FROM documents d '
        'WHERE (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s::text)',
        params,
    ).fetchone()[0]
    return [DocumentInfo(*row) for row in rows], total
