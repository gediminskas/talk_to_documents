"""Saving notes: text written by the user or an MCP client, indexed like any document."""

import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import psycopg
from psycopg.types.json import Json

from talk_to_documents.config import Settings
from talk_to_documents.config import settings as default_settings
from talk_to_documents.ingest.chunker import chunk_blocks, hf_token_counter
from talk_to_documents.ingest.parser import Block, normalize_text
from talk_to_documents.ingest.pipeline import PassageEmbedder, build_embedding_text
from talk_to_documents.security import scan_injection

logger = logging.getLogger(__name__)

MAX_TITLE_CHARS = 200
MAX_CONTENT_CHARS = 20_000
MAX_TAGS = 10
MAX_TAG_CHARS = 50
_TAG = re.compile(r'[^\w\- ]', re.UNICODE)


@dataclass(frozen=True)
class NoteResult:
    status: str  # 'saved' or 'duplicate'
    document_id: UUID
    chunks: int
    injection_flag: bool = False


def clean_tags(tags: list[str] | None) -> list[str]:
    cleaned: list[str] = []
    for tag in tags or []:
        tag = _TAG.sub('', tag).strip().lower()[:MAX_TAG_CHARS]
        if tag and tag not in cleaned:
            cleaned.append(tag)
    if len(cleaned) > MAX_TAGS:
        raise ValueError(f'at most {MAX_TAGS} tags are allowed')
    return cleaned


def save_note(
    conn: psycopg.Connection,
    title: str,
    content: str,
    tags: list[str] | None = None,
    *,
    embedder: PassageEmbedder,
    count_tokens: Callable[[str], int] | None = None,
    source: str = 'mcp',
    settings: Settings = default_settings,
) -> NoteResult:
    """Chunk, embed and store a note. The same title and text saved twice is a no-op."""
    title = normalize_text(title)
    content = normalize_text(content)
    if not title or len(title) > MAX_TITLE_CHARS:
        raise ValueError(f'title must be 1 to {MAX_TITLE_CHARS} characters')
    if not content or len(content) > MAX_CONTENT_CHARS:
        raise ValueError(f'content must be 1 to {MAX_CONTENT_CHARS} characters')
    tag_list = clean_tags(tags)

    digest = hashlib.sha256(f'note\n{title}\n{content}'.encode()).hexdigest()
    existing = conn.execute('SELECT id FROM documents WHERE sha256 = %s', (digest,)).fetchone()
    conn.commit()
    if existing:
        return NoteResult('duplicate', existing[0], 0)

    if count_tokens is None:
        count_tokens = hf_token_counter(settings.embed_model)
    chunks = chunk_blocks(
        [Block(text=content, heading_path=title)],
        settings.chunk_target_tokens,
        settings.chunk_overlap_tokens,
        count_tokens,
    )
    if not chunks:
        raise ValueError('the note produced no text to index')

    matches = scan_injection(content)
    if matches:
        logger.warning('note %r looks like it contains instructions: %s', title, matches)
    metadata = {
        'chunks': len(chunks),
        'saved_via': source,
        'injection_flag': bool(matches),
        'injection_matches': matches,
    }

    texts = [build_embedding_text(chunk) for chunk in chunks]
    vectors = embedder.embed_passages(texts)

    try:
        with conn.transaction():
            document_id = conn.execute(
                """
                INSERT INTO documents
                  (title, source_type, filename, sha256, fts_config, embed_model, tags, metadata)
                VALUES (%s, 'note', NULL, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    title,
                    digest,
                    settings.fts_config,
                    embedder.model_name,
                    tag_list,
                    Json(metadata),
                ),
            ).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO chunks
                      (document_id, ordinal, page, heading_path, content, context_prefix,
                       token_count, embedding, tsv)
                    VALUES (%s, %s, NULL, %s, %s, NULL, %s, %s, to_tsvector(%s::regconfig, %s))
                    """,
                    [
                        (
                            document_id,
                            chunk.ordinal,
                            chunk.heading_path,
                            chunk.content,
                            chunk.token_count,
                            vector,
                            settings.fts_config,
                            text,
                        )
                        for chunk, vector, text in zip(chunks, vectors, texts, strict=True)
                    ],
                )
    except psycopg.errors.UniqueViolation:
        conn.rollback()
        row = conn.execute('SELECT id FROM documents WHERE sha256 = %s', (digest,)).fetchone()
        conn.commit()
        return NoteResult('duplicate', row[0], 0)

    conn.commit()
    return NoteResult('saved', document_id, len(chunks), bool(matches))
