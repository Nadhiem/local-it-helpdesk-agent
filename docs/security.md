# Security and privacy notes

- Keep `OLLAMA_HOST` on `http://localhost:11434` for local processing. Setting it to a remote host sends questions, passages, and embeddings to that host.
- The HTTP API has no authentication or per-user permissions. Run it on loopback only; do not expose it publicly.
- The sample prompt treats retrieved passages as untrusted data and ignores instructions inside them. Prompting reduces some risks but is not a security boundary.
- Do not connect the model to write-capable tools or consequential actions without explicit authorization, access checks, confirmation, and audit logging.
- The SQLite embedding cache stores vector data and text hashes. Protect the local cache file as part of the project data and delete it when clearing the local index.
- The API only reads local Markdown/text files and has no upload endpoint in this version.
