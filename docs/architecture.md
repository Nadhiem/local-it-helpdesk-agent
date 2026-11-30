# Architecture notes

## Request path

1. The loader reads UTF-8 `.md` and `.txt` files under the selected folder.
2. Markdown headings establish section boundaries. Paragraphs are packed into bounded passages without combining neighboring sections. Each passage keeps a relative file path, section title, and approximate source line range.
3. BM25 ranks lexical matches. Semantic search uses cosine similarity over Ollama embeddings. Hybrid mode combines the lexical and semantic rankings with reciprocal-rank fusion (RRF), and only lets lexical matches contribute when at least half of the meaningful query terms occur in the passage.
4. EmbeddingGemma receives its recommended retrieval prefixes: search-query task text for questions and title/text formatting for passages. SQLite caches vectors by `(embedding model, SHA-256(formatted input))`. Changing a passage, section title, or embedding model creates a new cache entry automatically.
5. The chat model receives the question and only the top retrieved passages. It returns a JSON object constrained by a schema.
6. The application validates field types and citation labels before returning the result.

## Why keep multiple retrieval modes?

BM25 ranking is fast, transparent, and useful for exact identifiers. Semantic ranking is useful when a question and source use different wording. Hybrid RRF combines rank order without assuming BM25 and cosine scores share a scale. `evaluate.py` runs the same question set in each mode so retrieval changes can be compared against the same evidence labels.

## API boundaries

The FastAPI service reads documents from `sample_documents/` by default, or from `RAG_DOCS_DIR` when configured, and exposes health, document listing, and query routes. It does not accept uploads or execute actions suggested by the model. For a real customer deployment, add authentication, tenant isolation, access-aware retrieval, structured audit logs, request limits, and secret management before binding the service beyond loopback.
