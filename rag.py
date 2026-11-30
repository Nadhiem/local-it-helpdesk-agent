"""Document loading, heading-aware chunking, and keyword/vector retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


RetrievalMode = Literal["keyword", "semantic", "hybrid"]
SUPPORTED_EXTENSIONS = {".md", ".txt"}
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
    "or", "our", "the", "their", "this", "to", "us", "we", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}
MIN_HYBRID_TERM_COVERAGE = 0.5


@dataclass(frozen=True)
class Passage:
    source: str
    chunk_number: int
    section: str
    line_start: int
    line_end: int
    text: str


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 1 and token not in STOP_WORDS
    ]


def _split_words(text: str, max_chars: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    current_length = 0
    for word in words:
        added_length = len(word) + (1 if current else 0)
        if current and current_length + added_length > max_chars:
            chunks.append(" ".join(current))
            current = []
            current_length = 0
            added_length = len(word)
        current.append(word)
        current_length += added_length
    if current:
        chunks.append(" ".join(current))
    return chunks


def _split_section(
    source: str,
    section: str,
    heading: str,
    lines: list[tuple[int, str]],
    first_chunk_number: int,
    max_chars: int,
) -> list[Passage]:
    paragraphs: list[tuple[int, int, str]] = []
    buffer: list[str] = []
    paragraph_start = 0
    for line_number, line in lines:
        if not line.strip():
            if buffer:
                paragraphs.append((paragraph_start, line_number - 1, " ".join(buffer).strip()))
                buffer = []
        else:
            if not buffer:
                paragraph_start = line_number
            buffer.append(line.strip())
    if buffer:
        paragraphs.append((paragraph_start, lines[-1][0], " ".join(buffer).strip()))

    prefix = heading.strip()
    chunks: list[Passage] = []
    current_parts: list[str] = [prefix] if prefix else []
    current_length = len(prefix)
    current_start: int | None = None
    current_end: int | None = None

    def flush() -> None:
        nonlocal current_parts, current_length, current_start, current_end
        body = "\n\n".join(part for part in current_parts if part)
        if body.strip() and current_start is not None and current_end is not None:
            chunks.append(
                Passage(
                    source=source,
                    chunk_number=first_chunk_number + len(chunks),
                    section=section,
                    line_start=current_start,
                    line_end=current_end,
                    text=body,
                )
            )
        current_parts = [prefix] if prefix else []
        current_length = len(prefix)
        current_start = None
        current_end = None

    for line_start, line_end, paragraph in paragraphs:
        paragraph_budget = max(1, max_chars - len(prefix) - (2 if prefix else 0))
        pieces = _split_words(paragraph, paragraph_budget) if len(paragraph) > paragraph_budget else [paragraph]
        for piece in pieces:
            added = len(piece) + (2 if current_start is not None or current_parts else 0)
            if current_start is not None and current_length + added > max_chars:
                flush()
                added = len(piece) + (2 if prefix else 0)
            current_parts.append(piece)
            current_length += added
            if current_start is None:
                current_start = line_start
            current_end = line_end
    flush()
    return chunks


def chunk_text(text: str, source: str = "document.txt", max_chars: int = 900) -> list[Passage]:
    """Split text into bounded passages that stay within Markdown sections."""
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    lines = text.splitlines()
    sections: list[tuple[str, str, list[tuple[int, str]]]] = []
    heading = ""
    section = "Document"
    body_lines: list[tuple[int, str]] = []

    def flush_section() -> None:
        nonlocal body_lines
        sections.append((section, heading, body_lines))
        body_lines = []

    for line_number, line in enumerate(lines, start=1):
        match = re.match(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if source.lower().endswith(".md") and match:
            if heading or body_lines:
                flush_section()
            heading = line.strip()
            section = match.group(2).strip()
        else:
            body_lines.append((line_number, line))
    if heading or body_lines:
        flush_section()

    passages: list[Passage] = []
    for section_name, section_heading, section_lines in sections:
        passages.extend(
            _split_section(
                source,
                section_name,
                section_heading,
                section_lines,
                first_chunk_number=len(passages) + 1,
                max_chars=max_chars,
            )
        )
    return passages


def load_documents(directory: Path, max_chars: int = 900) -> list[Passage]:
    """Load UTF-8 Markdown/text files under a directory and split them into passages."""
    if not directory.exists():
        raise FileNotFoundError(f"Documents folder does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a documents folder: {directory}")

    passages: list[Passage] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"Document is not valid UTF-8: {path}") from error
        passages.extend(
            chunk_text(
                text,
                source=path.relative_to(directory).as_posix(),
                max_chars=max_chars,
            )
        )
    return passages


def keyword_ranking(query: str, passages: list[Passage]) -> list[tuple[int, float]]:
    """Rank passages with BM25, including corpus-level inverse document frequency."""
    query_terms = set(_tokens(query))
    if not query_terms:
        return []
    token_counts = [Counter(_tokens(passage.text)) for passage in passages]
    lengths = [sum(counts.values()) for counts in token_counts]
    average_length = sum(lengths) / len(lengths) if lengths else 0
    if average_length == 0:
        return []

    document_frequency = {
        term: sum(1 for counts in token_counts if counts.get(term, 0) > 0)
        for term in query_terms
    }
    k1 = 1.5
    b = 0.75
    scored: list[tuple[int, float]] = []
    for index, counts in enumerate(token_counts):
        score = 0.0
        for term in query_terms:
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            idf = math.log(1 + (len(passages) - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            length_normalizer = k1 * (1 - b + b * lengths[index] / average_length)
            score += idf * frequency * (k1 + 1) / (frequency + length_normalizer)
        if score > 0:
            scored.append((index, score))
    return sorted(scored, key=lambda item: item[1], reverse=True)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding vectors have different dimensions")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def retrieve(
    query: str,
    passages: list[Passage],
    top_k: int = 4,
    mode: RetrievalMode = "keyword",
    query_embedding: list[float] | None = None,
    passage_embeddings: list[list[float]] | None = None,
) -> list[tuple[Passage, float]]:
    """Retrieve passages using keyword, semantic, or reciprocal-rank fusion search."""
    if top_k < 1:
        return []
    keyword_scores = keyword_ranking(query, passages)
    if mode == "keyword":
        return [(passages[index], score) for index, score in keyword_scores[:top_k]]

    if query_embedding is None or passage_embeddings is None:
        raise ValueError(f"{mode} retrieval needs a query and passage embedding")
    if len(passage_embeddings) != len(passages):
        raise ValueError("Every passage must have a corresponding embedding")

    semantic_scores = [cosine_similarity(query_embedding, vector) for vector in passage_embeddings]
    semantic_ranking = sorted(range(len(passages)), key=lambda index: semantic_scores[index], reverse=True)
    if mode == "semantic":
        return [(passages[index], semantic_scores[index]) for index in semantic_ranking[:top_k]]
    if mode != "hybrid":
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    query_terms = set(_tokens(query))
    qualified_keyword_scores = [
        (index, score)
        for index, score in keyword_scores
        if len(query_terms.intersection(_tokens(passages[index].text))) / len(query_terms)
        >= MIN_HYBRID_TERM_COVERAGE
    ]
    keyword_rank = {index: rank for rank, (index, _) in enumerate(qualified_keyword_scores, start=1)}
    semantic_rank = {index: rank for rank, index in enumerate(semantic_ranking, start=1)}
    fused: list[tuple[int, float]] = []
    rrf_constant = 60
    for index in range(len(passages)):
        keyword_component = 0.45 / (rrf_constant + keyword_rank[index]) if index in keyword_rank else 0.0
        semantic_component = 0.55 / (rrf_constant + semantic_rank[index])
        fused.append((index, keyword_component + semantic_component))
    fused.sort(key=lambda item: item[1], reverse=True)
    return [(passages[index], score) for index, score in fused[:top_k]]
