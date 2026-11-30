"""Local-only HTTP API for document Q&A and support triage."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ask_docs import answer_question
from agent import triage_issue
from ollama_client import DEFAULT_EMBEDDING_MODEL, OLLAMA_HOST
from rag import RetrievalMode


DOCS_DIR = Path(
    os.getenv("RAG_DOCS_DIR", str(Path(__file__).parent / "sample_documents"))
).expanduser().resolve()
app = FastAPI(
    title="Local IT Helpdesk Agent",
    description="A local-first, read-only support triage agent with runbook tools and cited guidance.",
    version="0.2.0",
)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)
    retrieval: Literal["keyword", "semantic", "hybrid"] = "hybrid"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


class TriageRequest(BaseModel):
    issue: str = Field(min_length=10, max_length=6000)


@app.get("/health")
def health() -> dict[str, str]:
    try:
        with urlopen(f"{OLLAMA_HOST}/api/version", timeout=2) as response:
            if response.status != 200:
                raise HTTPException(status_code=503, detail="Ollama is not ready")
    except (URLError, TimeoutError) as error:
        raise HTTPException(status_code=503, detail="Ollama is not reachable") from error
    return {"status": "ok", "ollama": "connected"}


@app.get("/documents")
def list_documents() -> dict[str, list[str]]:
    if not DOCS_DIR.exists():
        return {"documents": []}
    documents = sorted(
        path.relative_to(DOCS_DIR).as_posix()
        for path in DOCS_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}
    )
    return {"documents": documents}


@app.post("/query")
def query_documents(request: QueryRequest) -> dict[str, object]:
    try:
        return answer_question(
            request.question,
            DOCS_DIR,
            top_k=request.top_k,
            retrieval_mode=request.retrieval,
            embedding_model=request.embedding_model,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.post("/triage")
def triage_support_issue(request: TriageRequest) -> dict[str, object]:
    """Run the bounded agent loop against the configured local runbooks."""
    try:
        return triage_issue(request.issue, DOCS_DIR)
    except (FileNotFoundError, NotADirectoryError, ValueError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
