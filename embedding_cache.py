"""Persistent SQLite cache for locally generated document/query embeddings."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from ollama_client import DEFAULT_EMBEDDING_MODEL, embed_texts


def cached_embeddings(
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    cache_path: Path | None = None,
    batch_size: int = 32,
) -> list[list[float]]:
    """Return embeddings, computing and caching only text not already in SQLite."""
    if not texts:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if cache_path is None:
        configured = os.getenv("RAG_CACHE_PATH")
        cache_path = Path(configured) if configured else Path(__file__).parent / "data" / "embeddings.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    hashes = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts]
    unique_texts = dict(zip(hashes, texts))
    vectors: dict[str, list[float]] = {}

    with closing(sqlite3.connect(cache_path)) as connection:
        with connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS embeddings (
                    model TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    PRIMARY KEY (model, text_sha256)
                )"""
            )
            for text_hash in unique_texts:
                row = connection.execute(
                    "SELECT vector_json FROM embeddings WHERE model = ? AND text_sha256 = ?",
                    (model, text_hash),
                ).fetchone()
                if row:
                    vectors[text_hash] = json.loads(row[0])

            missing = [(text_hash, text) for text_hash, text in unique_texts.items() if text_hash not in vectors]
            for offset in range(0, len(missing), batch_size):
                batch = missing[offset : offset + batch_size]
                generated = embed_texts([text for _, text in batch], model=model)
                for (text_hash, _), vector in zip(batch, generated):
                    normalized = [float(value) for value in vector]
                    vectors[text_hash] = normalized
                    connection.execute(
                        "INSERT OR REPLACE INTO embeddings(model, text_sha256, vector_json) VALUES (?, ?, ?)",
                        (model, text_hash, json.dumps(normalized, separators=(",", ":"))),
                    )
    return [vectors[text_hash] for text_hash in hashes]
