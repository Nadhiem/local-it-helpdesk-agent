"""Small standard-library client for Ollama's local API."""

from __future__ import annotations

import json
import os
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:3b")
DEFAULT_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "embeddinggemma")


def _post_json(path: str, body: dict[str, Any]) -> dict[str, Any]:
    request = Request(
        f"{OLLAMA_HOST}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        if error.code == 404 and path == "/api/embed":
            raise RuntimeError(
                f"Embedding model '{body.get('model')}' is unavailable. "
                f"Install it with: ollama pull {body.get('model')}"
            ) from error
        raise RuntimeError(f"Ollama returned HTTP {error.code}: {detail}") from error
    except URLError as error:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_HOST}. Open Ollama and make sure "
            "its local server is running."
        ) from error
    except TimeoutError as error:
        raise RuntimeError("The Ollama request timed out. Try again.") from error

    if not isinstance(result, dict):
        raise RuntimeError("Ollama returned an unexpected non-object response.")
    return result


def chat_json(messages: list[dict[str, str]], schema: dict[str, Any]) -> dict[str, Any]:
    """Call Ollama with a JSON Schema constrained response."""
    payload = _post_json(
        "/api/chat",
        {
            "model": CHAT_MODEL,
            "stream": False,
            "format": schema,
            "options": {"temperature": 0.2},
            "messages": messages,
        },
    )
    try:
        result = json.loads(payload["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Ollama returned an unexpected chat response: {payload!r}") from error
    if not isinstance(result, dict):
        raise RuntimeError("The model response must be a JSON object.")
    return result


def chat_with_tools(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    response_schema: dict[str, Any],
) -> dict[str, Any]:
    """Call Ollama with function tools and a schema for the final assistant reply."""
    payload = _post_json(
        "/api/chat",
        {
            "model": CHAT_MODEL,
            "stream": False,
            "format": response_schema,
            "options": {"temperature": 0.1},
            "messages": messages,
            "tools": tools,
        },
    )
    message = payload.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("Ollama returned an unexpected tool-call response.")
    return message


def embed_texts(texts: list[str], model: str = DEFAULT_EMBEDDING_MODEL) -> list[list[float]]:
    """Generate embeddings for a batch of texts using Ollama's /api/embed endpoint."""
    if not texts:
        return []
    payload = _post_json(
        "/api/embed",
        {"model": model, "input": texts, "truncate": False},
    )
    embeddings = payload.get("embeddings")
    if (
        not isinstance(embeddings, list)
        or len(embeddings) != len(texts)
        or any(not isinstance(vector, list) for vector in embeddings)
    ):
        raise RuntimeError("Ollama returned embeddings in an unexpected format.")
    return embeddings
