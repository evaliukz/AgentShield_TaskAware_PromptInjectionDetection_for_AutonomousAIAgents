from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Literal

from milestones.milestone5.src.storage import SQLiteRepository
from milestones.milestone5.src.types import Principal, RetrievalHit

RetrievalMode = Literal["lexical", "vector", "hybrid"]
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


class PermissionAwareRetriever:
    """Tenant/role-filtered lexical, sparse-vector, and rank-fusion retrieval."""

    def __init__(self, repository: SQLiteRepository) -> None:
        self._repository = repository

    def retrieve(
        self,
        query: str,
        principal: Principal,
        *,
        mode: RetrievalMode = "hybrid",
        limit: int = 5,
        now: str | None = None,
    ) -> tuple[RetrievalHit, ...]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Retrieval query must be a non-empty string.")
        if mode not in {"lexical", "vector", "hybrid"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        if limit < 1:
            raise ValueError("Retrieval limit must be at least one.")
        if not principal.tenant_id.strip():
            raise ValueError("Principal tenant ID must not be empty.")

        refs = self._repository.authorized_document_refs(
            principal.tenant_id,
            principal.roles,
            _normalize_timestamp(now or _utc_now()),
        )
        # Content is not read from the repository until tenant and role checks pass.
        chunks = self._repository.get_chunks_for_refs(principal.tenant_id, refs)
        if not chunks:
            return ()

        query_terms = _tokens(query)
        if not query_terms:
            return ()
        lexical_scores = _bm25_scores(query_terms, chunks)
        vector_scores = _tfidf_cosine_scores(query_terms, chunks)

        if mode == "lexical":
            ranked = _sort_scores(lexical_scores, chunks)
        elif mode == "vector":
            ranked = _sort_scores(vector_scores, chunks)
        else:
            lexical_rank = _rank_map(_sort_scores(lexical_scores, chunks))
            vector_rank = _rank_map(_sort_scores(vector_scores, chunks))
            fused = {
                chunk["chunk_id"]: 1 / (60 + lexical_rank[chunk["chunk_id"]])
                + 1 / (60 + vector_rank[chunk["chunk_id"]])
                for chunk in chunks
            }
            ranked = _sort_scores(fused, chunks)

        by_chunk = {chunk["chunk_id"]: chunk for chunk in chunks}
        return tuple(
            RetrievalHit(
                document_id=by_chunk[chunk_id]["document_id"],
                document_version=by_chunk[chunk_id]["document_version"],
                chunk_id=chunk_id,
                title=by_chunk[chunk_id]["title"],
                source=by_chunk[chunk_id]["source"],
                content=by_chunk[chunk_id]["content"],
                score=score,
                rank=index + 1,
            )
            for index, (chunk_id, score) in enumerate(ranked[:limit])
        )

def _tokens(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_PATTERN.findall(text)]


def _bm25_scores(
    query_terms: list[str], chunks: tuple[dict[str, str], ...]
) -> dict[str, float]:
    tokenized = {chunk["chunk_id"]: _tokens(chunk["content"]) for chunk in chunks}
    lengths = [len(tokens) for tokens in tokenized.values()]
    average_length = sum(lengths) / max(len(lengths), 1)
    document_frequency: Counter[str] = Counter()
    for terms in tokenized.values():
        document_frequency.update(set(terms))

    count = len(chunks)
    scores: dict[str, float] = {}
    for chunk in chunks:
        terms = tokenized[chunk["chunk_id"]]
        frequencies = Counter(terms)
        score = 0.0
        for term in query_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse = math.log(
                1 + (count - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            normalization = frequency + 1.2 * (
                1 - 0.75 + 0.75 * len(terms) / max(average_length, 1.0)
            )
            score += inverse * frequency * 2.2 / normalization
        scores[chunk["chunk_id"]] = score
    return scores


def _tfidf_cosine_scores(
    query_terms: list[str], chunks: tuple[dict[str, str], ...]
) -> dict[str, float]:
    tokenized = {chunk["chunk_id"]: _tokens(chunk["content"]) for chunk in chunks}
    document_frequency: Counter[str] = Counter()
    for terms in tokenized.values():
        document_frequency.update(set(terms))
    count = len(chunks)
    idf = {
        term: math.log((count + 1) / (frequency + 1)) + 1
        for term, frequency in document_frequency.items()
    }

    query_counts = Counter(query_terms)
    query_vector = {
        term: (1 + math.log(freq)) * idf[term]
        for term, freq in query_counts.items()
        if term in idf
    }
    query_norm = math.sqrt(sum(value * value for value in query_vector.values()))
    scores: dict[str, float] = {}
    for chunk_id, terms in tokenized.items():
        counts = Counter(terms)
        vector = {
            term: (1 + math.log(freq)) * idf[term]
            for term, freq in counts.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        dot = sum(value * query_vector.get(term, 0.0) for term, value in vector.items())
        scores[chunk_id] = dot / (norm * query_norm) if norm and query_norm else 0.0
    return scores


def _sort_scores(
    scores: dict[str, float], chunks: tuple[dict[str, str], ...]
) -> list[tuple[str, float]]:
    order = {chunk["chunk_id"]: i for i, chunk in enumerate(chunks)}
    return sorted(scores.items(), key=lambda item: (-item[1], order[item[0]]))


def _rank_map(ranked: list[tuple[str, float]]) -> dict[str, int]:
    return {chunk_id: index + 1 for index, (chunk_id, _) in enumerate(ranked)}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_timestamp(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Retrieval time must be a valid ISO-8601 value.") from exc
    if parsed.utcoffset() is None:
        raise ValueError("Retrieval time must include a timezone offset.")
    return parsed.astimezone(timezone.utc).isoformat()
