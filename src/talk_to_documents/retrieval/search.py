"""Single-list retrieval queries: vector search and keyword search, with optional filters."""

import math
from dataclasses import dataclass
from uuid import UUID

import numpy as np
import psycopg

from talk_to_documents.config import settings


@dataclass(frozen=True)
class SearchHit:
    chunk_id: UUID
    document_id: UUID
    title: str
    page: int | None
    heading_path: str | None
    content: str
    score: float  # vector: cosine similarity; keyword: BM25-style score (higher is better)


# Optional filters. The explicit casts matter: without them Postgres cannot infer the type
# of a NULL parameter.
_FILTERS = """
  (%(source_type)s::text IS NULL OR d.source_type = %(source_type)s::text)
  AND (%(tags)s::text[] IS NULL OR d.tags && %(tags)s::text[])
"""


def vector_search(
    conn: psycopg.Connection,
    query_vector: np.ndarray,
    k: int = 5,
    *,
    source_type: str | None = None,
    tags: list[str] | None = None,
) -> list[SearchHit]:
    """Nearest chunks by cosine distance. `<=>` is cosine distance (smaller is closer).

    Note: with an HNSW index and a selective filter, fewer than `k` rows can come back,
    because the filter is applied after the index scan.
    """
    rows = conn.execute(
        f"""
        SELECT c.id, c.document_id, d.title, c.page, c.heading_path, c.content,
               1 - (c.embedding <=> %(qvec)s) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE {_FILTERS}
        ORDER BY c.embedding <=> %(qvec)s
        LIMIT %(k)s
        """,
        {'qvec': query_vector, 'k': k, 'source_type': source_type, 'tags': tags},
    ).fetchall()
    return [SearchHit(*row) for row in rows]


def keyword_search(
    conn: psycopg.Connection,
    query: str,
    k: int = 5,
    fts_config: str | None = None,
    *,
    source_type: str | None = None,
    tags: list[str] | None = None,
    max_doc_freq: float | None = None,
) -> list[SearchHit]:
    """Full-text search using the same config the documents were indexed with.

    A natural-language question never has all its words in one chunk, so requiring every word
    (AND) finds nothing. Instead a chunk matches if it holds ANY query word, and chunks are
    ranked like BM25 without length normalisation: each query word adds its rarity (idf), with
    diminishing returns for repeated mentions. Words found in more than `max_doc_freq` of all
    chunks ("the", "of", "does") are dropped, unless that would leave nothing (then the three
    rarest words are kept). A query with a double quote keeps the exact websearch syntax
    (phrases, AND), for people who want precise matching.
    """
    config = fts_config or settings.fts_config
    limit = settings.keyword_max_doc_freq if max_doc_freq is None else max_doc_freq
    if '"' in query:
        return _exact_search(conn, query, k, config, source_type, tags)

    terms = [
        row[0]
        for row in conn.execute(
            'SELECT lexeme FROM unnest(to_tsvector(%s::regconfig, %s))', (config, query)
        ).fetchall()
    ]
    weights = _term_weights(conn, terms, config, limit)
    if not weights:
        return []
    names = list(weights)
    rows = conn.execute(
        f"""
        WITH q AS (
          SELECT string_agg('(' || plainto_tsquery(%(cfg)s::regconfig, term)::text || ')', ' | ')
                 ::tsquery AS q
          FROM unnest(%(terms)s::text[]) AS term
          WHERE plainto_tsquery(%(cfg)s::regconfig, term)::text <> ''
        )
        SELECT c.id, c.document_id, d.title, c.page, c.heading_path, c.content,
               (SELECT coalesce(sum(w.idf * u.tf * 2.2 / (u.tf + 1.2)), 0)
                  FROM unnest(%(terms)s::text[], %(idfs)s::float8[]) AS w(term, idf)
                  JOIN LATERAL (
                    SELECT coalesce(array_length(t.positions, 1), 1) AS tf
                    FROM unnest(c.tsv) AS t WHERE t.lexeme = w.term
                  ) u ON true) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id, q
        WHERE d.fts_config = %(cfg)s::text AND c.tsv @@ q.q AND {_FILTERS}
        ORDER BY score DESC, c.id
        LIMIT %(k)s
        """,
        {
            'cfg': config,
            'terms': names,
            'idfs': [weights[name] for name in names],
            'k': k,
            'source_type': source_type,
            'tags': tags,
        },
    ).fetchall()
    return [SearchHit(*row) for row in rows]


def _term_weights(
    conn: psycopg.Connection, terms: list[str], config: str, max_doc_freq: float
) -> dict[str, float]:
    """BM25 idf for each query word that occurs in the corpus; very common words are dropped."""
    if not terms:
        return {}
    total = conn.execute(
        'SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id '
        'WHERE d.fts_config = %s::text',
        (config,),
    ).fetchone()[0]
    rows = conn.execute(
        """
        SELECT t.term, count(c.id)
        FROM unnest(%(terms)s::text[]) AS t(term)
        LEFT JOIN LATERAL (
            SELECT ch.id FROM chunks ch JOIN documents d ON d.id = ch.document_id
            WHERE d.fts_config = %(cfg)s::text
              AND ch.tsv @@ plainto_tsquery(%(cfg)s::regconfig, t.term)
        ) c ON true
        GROUP BY t.term
        """,
        {'terms': terms, 'cfg': config},
    ).fetchall()
    frequency = {term: count for term, count in rows if count > 0}  # unseen words match nothing
    keep = {t: n for t, n in frequency.items() if n <= max_doc_freq * total}
    if not keep:  # every word is common: do not strip the query down to nothing
        keep = dict(sorted(frequency.items(), key=lambda item: item[1])[:3])
    return {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in keep.items()}


def _exact_search(
    conn: psycopg.Connection,
    query: str,
    k: int,
    config: str,
    source_type: str | None,
    tags: list[str] | None,
) -> list[SearchHit]:
    """Websearch syntax: quoted phrases, `or`, `-word`; plain words are combined with AND."""
    rows = conn.execute(
        f"""
        SELECT c.id, c.document_id, d.title, c.page, c.heading_path, c.content,
               ts_rank_cd(c.tsv, q) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id,
             websearch_to_tsquery(%(cfg)s::regconfig, %(q)s) AS q
        WHERE d.fts_config = %(cfg)s::text AND c.tsv @@ q AND {_FILTERS}
        ORDER BY score DESC
        LIMIT %(k)s
        """,
        {'cfg': config, 'q': query, 'k': k, 'source_type': source_type, 'tags': tags},
    ).fetchall()
    return [SearchHit(*row) for row in rows]
