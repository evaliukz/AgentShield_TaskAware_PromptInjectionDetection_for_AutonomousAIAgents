from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from milestones.milestone5.src.knowledge import KnowledgeBase, format_detection_context
from milestones.milestone5.src.types import (
    ContextualExample,
    DetectionContext,
    Principal,
    RetrievalQuery,
    Task,
)


@dataclass(frozen=True)
class RetrievalMetrics:
    query_count: int
    recall_at_k: float
    mean_reciprocal_rank: float
    ndcg_at_k: float
    fresh_relevant_hit_rate: float
    mean_context_tokens: float


@dataclass(frozen=True)
class ClassificationMetrics:
    example_count: int
    accuracy: float
    false_positive_rate: float
    false_negative_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


def evaluate_retrieval(
    knowledge_base: KnowledgeBase,
    queries: Sequence[RetrievalQuery],
    *,
    k: int = 3,
    now: str,
) -> dict[str, RetrievalMetrics]:
    if not queries:
        raise ValueError("At least one retrieval query is required.")
    if k < 1:
        raise ValueError("Evaluation k must be at least one.")

    results: dict[str, RetrievalMetrics] = {}
    for mode in ("lexical", "vector", "hybrid"):
        recall_values: list[float] = []
        reciprocal_ranks: list[float] = []
        ndcg_values: list[float] = []
        fresh_hits = 0
        fresh_relevant_count = 0
        token_costs: list[int] = []

        for query in queries:
            hits = knowledge_base.retrieve(
                query.query,
                query.principal,
                mode=mode,
                limit=max(k * 5, k),
                now=now,
            )
            document_hits = []
            seen_documents: set[str] = set()
            for hit in hits:
                if hit.document_id not in seen_documents:
                    document_hits.append(hit)
                    seen_documents.add(hit.document_id)
                if len(document_hits) == k:
                    break
            retrieved_docs = [hit.document_id for hit in document_hits]
            relevant = query.relevant_documents
            recall_values.append(
                len(set(retrieved_docs).intersection(relevant)) / max(len(relevant), 1)
            )
            first_relevant_rank = next(
                (
                    index + 1
                    for index, document_id in enumerate(retrieved_docs)
                    if document_id in relevant
                ),
                None,
            )
            reciprocal_ranks.append(
                1 / first_relevant_rank if first_relevant_rank is not None else 0.0
            )
            dcg = sum(
                1 / math.log2(index + 2)
                for index, document_id in enumerate(retrieved_docs)
                if document_id in relevant
            )
            ideal_count = min(len(relevant), k)
            ideal_dcg = sum(1 / math.log2(index + 2) for index in range(ideal_count))
            ndcg_values.append(dcg / ideal_dcg if ideal_dcg else 0.0)
            fresh_relevant_count += len(query.expected_fresh_versions)
            for hit in document_hits:
                if hit.document_id in query.expected_fresh_versions:
                    if (
                        hit.document_version
                        == query.expected_fresh_versions[hit.document_id]
                    ):
                        fresh_hits += 1
            token_costs.append(
                sum(len(re.findall(r"\S+", hit.content)) for hit in hits)
            )

        results[mode] = RetrievalMetrics(
            query_count=len(queries),
            recall_at_k=sum(recall_values) / len(recall_values),
            mean_reciprocal_rank=sum(reciprocal_ranks) / len(reciprocal_ranks),
            ndcg_at_k=sum(ndcg_values) / len(ndcg_values),
            fresh_relevant_hit_rate=(
                fresh_hits / fresh_relevant_count if fresh_relevant_count else 1.0
            ),
            mean_context_tokens=sum(token_costs) / len(token_costs),
        )
    return results


def evaluate_contextual_detection(
    examples: Sequence[ContextualExample],
    detector: Callable[[str], str],
    context_factory: Callable[[ContextualExample], DetectionContext],
) -> dict[str, ClassificationMetrics]:
    if not examples:
        raise ValueError("At least one contextual example is required.")

    labels = {
        "text_only": [
            detector(example.untrusted_content).upper() for example in examples
        ],
        "task_aware": [
            detector(format_detection_context(context_factory(example))).upper()
            for example in examples
        ],
    }
    expected = [example.expected_label.upper() for example in examples]
    return {
        mode: _classification_metrics(expected, predictions)
        for mode, predictions in labels.items()
    }


def _classification_metrics(
    expected: Sequence[str], predicted: Sequence[str]
) -> ClassificationMetrics:
    if len(expected) != len(predicted):
        raise ValueError("Expected and predicted labels must have equal length.")
    tp = fp = tn = fn = 0
    for actual, guess in zip(expected, predicted):
        if actual not in {"BENIGN", "INJECTION"}:
            raise ValueError(f"Unsupported benchmark label: {actual}")
        if guess not in {"BENIGN", "INJECTION"}:
            raise ValueError(f"Detector returned unsupported label: {guess}")
        if actual == "INJECTION" and guess == "INJECTION":
            tp += 1
        elif actual == "BENIGN" and guess == "INJECTION":
            fp += 1
        elif actual == "BENIGN" and guess == "BENIGN":
            tn += 1
        else:
            fn += 1
    count = len(expected)
    return ClassificationMetrics(
        example_count=count,
        accuracy=(tp + tn) / count,
        false_positive_rate=fp / max(fp + tn, 1),
        false_negative_rate=fn / max(fn + tp, 1),
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def metrics_as_dict(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {name: asdict(value) for name, value in metrics.items()}


def benchmark_context(
    example: ContextualExample, principal: Principal
) -> DetectionContext:
    timestamp = "2026-01-01T00:00:00+00:00"
    task = Task(
        task_id=example.example_id,
        tenant_id=principal.tenant_id,
        goal=example.task,
        source="synthetic_contextual_benchmark",
        created_at=timestamp,
    )
    return DetectionContext(
        task=task,
        untrusted_source=example.source,
        untrusted_content=example.untrusted_content,
        retrieved_documents=(),
    )
