"""Voyage AI embeddings and reranking for filing chunks."""

import os
from functools import lru_cache

import voyageai
from psycopg2.extras import execute_values
from sqlalchemy import text
from tqdm import tqdm

from . import config, db


@lru_cache(maxsize=1)
def voyage_client():
    return voyageai.Client(api_key=os.getenv("VOYAGE_API_KEY"))


def to_pgvector(values):
    return "[" + ",".join(map(str, values)) + "]"


def _embed(texts, input_type):
    """Vectors for a list of texts. voyage-3-lite has a fixed size (512); later models take one."""
    size = {} if config.EMBEDDING_MODEL == "voyage-3-lite" else {"output_dimension": config.EMBEDDING_DIMENSION}
    return voyage_client().embed(texts=texts, model=config.EMBEDDING_MODEL, input_type=input_type, **size).embeddings


def embed_query(query_text):
    return _embed([query_text], "query")[0]


def chunk_input(context, chunk_text):
    """What is embedded, and what the reranker reads: the context line, then the chunk."""
    return f"{context}\n{chunk_text}" if context else chunk_text


def rerank(query_text, documents):
    """[relevance 0-1] for each document, by a cross-encoder that reads query and document together."""
    result = voyage_client().rerank(query_text, documents, model=config.RERANK_MODEL)
    scores = [0.0] * len(documents)
    for r in result.results:
        scores[r.index] = r.relevance_score
    return scores


_STALE = "(embedding IS NULL OR embedding_model IS DISTINCT FROM :model)"


def embed_pending(reset=False):
    """Embed every chunk with no embedding by the configured model. Returns (embedded, failed)."""
    engine = db.get_engine()
    with engine.begin() as conn:
        if reset:
            conn.execute(text("DROP INDEX IF EXISTS idx_chunks_embedding_hnsw"))
            conn.execute(text("UPDATE document_chunks SET embedding = NULL, embedding_model = NULL"))
        db.ensure_vector_column(conn, config.EMBEDDING_DIMENSION)
        total, everything = conn.execute(text(f"SELECT count(*) FILTER (WHERE {_STALE}), count(*) FROM document_chunks"),
                                         {"model": config.EMBEDDING_MODEL}).one()
        if total > 0.2 * everything:  # far quicker to build the index once than to update it row by row
            conn.execute(text("DROP INDEX IF EXISTS idx_chunks_embedding_hnsw"))

    if total == 0:
        with engine.begin() as conn:
            db.ensure_vector_index(conn)
        print("✓ All chunks already embedded")
        return 0, 0

    print(f"Embedding {total:,} chunks with {config.EMBEDDING_MODEL} ({config.EMBEDDING_DIMENSION} dims)")
    embedded = failed = 0
    last_id = 0  # keyset pagination: a failing batch is skipped, never re-fetched forever
    with tqdm(total=total) as bar:
        while True:
            with engine.connect() as conn:
                batch = conn.execute(text(f"""
                    SELECT id, context, chunk_text FROM document_chunks
                    WHERE {_STALE} AND id > :last_id
                    ORDER BY id LIMIT :n
                """), {"last_id": last_id, "n": config.EMBEDDING_BATCH_SIZE, "model": config.EMBEDDING_MODEL}).fetchall()
            if not batch:
                break
            last_id = batch[-1][0]
            try:
                vectors = _embed([chunk_input(r[1], r[2]) for r in batch], "document")
            except Exception as e:
                print(f"\n✗ Batch ending at id {last_id} failed: {e}")
                failed += len(batch)
                bar.update(len(batch))
                continue
            store(engine, [(r[0], v) for r, v in zip(batch, vectors)])
            embedded += len(batch)
            bar.update(len(batch))
    with engine.begin() as conn:
        db.ensure_vector_index(conn)
    print(f"✓ Embedded {embedded:,} chunks" + (f", {failed:,} failed (re-run to retry)" if failed else ""))
    return embedded, failed


def store(engine, vectors):
    """Write [(chunk id, vector)] embedded by the configured model."""
    with engine.begin() as conn:
        execute_values(conn.connection.cursor(), """
            UPDATE document_chunks c SET embedding = v.e::vector, embedding_model = v.m
            FROM (VALUES %s) AS v(id, e, m) WHERE c.id = v.id
        """, [(i, to_pgvector(v), config.EMBEDDING_MODEL) for i, v in vectors], page_size=500)
