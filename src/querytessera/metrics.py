"""Retrieval diagnostics using explicit judgments, never inferred text labels."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Real


def evaluate_retrieval(rankings: Mapping[str, Sequence[str]],
                       qrels: Mapping[str, Mapping[str, float]], k: int = 6) -> dict:
    """Compute macro Hit, Recall, MRR and linear-gain nDCG at a fixed cutoff.

    Every qrels query contributes to the mean. Missing rankings count as zero;
    extra unjudged query identities are errors. Positive grades define relevant
    candidates. An absent document judgment contributes zero gain, which does
    not assert that its content is irrelevant. Queries with no positive labels
    receive zeros and remain in the denominator. Ties must be resolved before
    this function, for example by top_k's declared deterministic ordering.
    Per-query gain scaling keeps nDCG finite for large finite grades without
    changing its linear-gain ratio.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if not qrels:
        raise ValueError("At least one judged query is required")
    if set(rankings) - set(qrels):
        raise ValueError("Rankings contain queries absent from the explicit judgments")
    per_query = {}
    for query, labels in qrels.items():
        if not isinstance(query, str) or not query.strip() or not isinstance(labels, Mapping):
            raise ValueError("Judgments require nonempty query IDs and document-to-grade mappings")
        for document, grade in labels.items():
            if not isinstance(document, str) or not document.strip() or isinstance(grade, bool) or not isinstance(grade, Real) or not math.isfinite(grade) or grade < 0:
                raise ValueError("Judgments require nonempty document IDs and finite nonnegative grades")
        ranking = rankings.get(query, ())
        if isinstance(ranking, (str, bytes)):
            raise ValueError("Each ranking must be a sequence of document IDs")
        ranking = tuple(ranking)
        if any(not isinstance(document, str) or not document.strip() for document in ranking) or len(set(ranking)) != len(ranking):
            raise ValueError("Rankings contain invalid or duplicate document IDs")
        relevant = {document for document, grade in labels.items() if grade > 0}
        positions = [position for position, document in enumerate(ranking[:k], 1) if document in relevant]
        # nDCG is invariant to a common positive gain scale. Bounding each
        # contribution avoids inf/inf when individually finite grades are huge.
        gain_scale = max((float(grade) for grade in labels.values()), default=0.0)
        gains = {document: float(grade) / gain_scale if gain_scale else 0.0
                 for document, grade in labels.items()}
        dcg = sum(gains.get(document, 0.0) / math.log2(position + 1)
                  for position, document in enumerate(ranking[:k], 1))
        ideal = sum(float(grade) / math.log2(position + 1)
                    for position, grade in enumerate(sorted(gains.values(), reverse=True)[:k], 1))
        per_query[query] = {
            "hit": float(bool(positions)),
            "recall": len(positions) / len(relevant) if relevant else 0.0,
            "mrr": 1 / positions[0] if positions else 0.0,
            "ndcg": dcg / ideal if ideal else 0.0,
        }
    means = {metric: sum(row[metric] for row in per_query.values()) / len(per_query)
             for metric in ("hit", "recall", "mrr", "ndcg")}
    return {"k": k, "query_count": len(per_query), "mean": means,
            "per_query": per_query, "missing_queries": sorted(set(qrels) - set(rankings)),
            "gain": "linear nonnegative grades", "unjudged": "zero gain, not a factual irrelevance label"}
