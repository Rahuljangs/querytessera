"""Flat cosine and a separate question channel, without candidate filtering."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import numpy as np

from ._validation import identifiers, ownership, support_links, weight
from .vectors import normalize_rows


def cosine_scores(query_vectors, chunk_vectors) -> np.ndarray:
    """Return query-by-chunk cosine scores; source/query inputs stay unchanged."""
    queries = normalize_rows(query_vectors)
    chunks = normalize_rows(chunk_vectors, dimensions=queries.shape[1])
    return queries @ chunks.T


def document_question_channel_scores(query_vectors, chunk_vectors, question_vectors, *,
                            chunk_document_ids: Sequence[str],
                            question_document_ids: Sequence[str],
                            beta: float = 1.0,
                            target_documents: Iterable[str] | None = None) -> np.ndarray:
    """Convenience variant broadcasting an own-document margin to its chunks.

    score = chunk_cosine + beta * (best_own_question_cosine
                                  - best_other_document_question_cosine)

    At least two question-owning documents are required for the other-document
    maximum to exist. The competitor is drawn only from the supplied question
    bank. Every non-target score is exactly the corresponding flat score. All
    source chunks remain candidates; this function never applies a hard filter.
    Scores may exceed the [-1, 1] cosine interval after the margin is added.
    An overflowing finite weight raises ValueError rather than returning infinity.
    """
    beta = weight(beta, "beta")
    queries = normalize_rows(query_vectors)
    chunks = normalize_rows(chunk_vectors, dimensions=queries.shape[1])
    questions = normalize_rows(question_vectors, dimensions=queries.shape[1])
    owners = identifiers(chunk_document_ids, len(chunks), "chunk_document_ids")
    query_owners = identifiers(question_document_ids, len(questions), "question_document_ids")
    documents = ownership(owners, query_owners, target_documents)
    if len(documents) < 2:
        raise ValueError("Question-channel margin requires at least two question-owning documents")
    scores = queries @ chunks.T
    question_scores = queries @ questions.T
    per_document = np.column_stack([
        question_scores[:, [i for i, owner in enumerate(query_owners) if owner == document]].max(axis=1)
        for document in documents
    ])
    # Two largest document maxima suffice, including ties: when the selected
    # owner supplies the maximum, the runner-up belongs to a different owner.
    best_owner = per_document.argmax(axis=1)
    best = per_document.max(axis=1)
    second = np.partition(per_document, -2, axis=1)[:, -2]
    for index, document in enumerate(documents):
        competitor = np.where(best_owner == index, second, best)
        margin = per_document[:, index] - competitor
        rows = [i for i, owner in enumerate(owners) if owner == document]
        with np.errstate(over="ignore"):
            scores[:, rows] += beta * margin[:, None]
    if not np.isfinite(scores).all():
        raise ValueError("Question-channel scores overflowed; reduce beta")
    return scores


def question_channel_scores(query_vectors, chunk_vectors, question_vectors, *,
                            chunk_document_ids: Sequence[str],
                            question_document_ids: Sequence[str],
                            chunk_ids: Sequence[str] | None = None,
                            question_support_ids: Sequence[Sequence[str]] | None = None,
                            beta: float = 1.0,
                            target_documents: Iterable[str] | None = None) -> np.ndarray:
    """Score explicit chunk support against the best other-document question.

    With support links: base cosine + beta * (best question citing this chunk
    - best question owned by another document). Uncovered chunks keep their
    exact base scores. At least two question-owning documents are required.

    If both chunk_ids and question_support_ids are omitted, this delegates to
    the separately named document-broadcast convenience variant. That variant
    is a different mechanism: it does not restrict evidence to cited chunks.
    """
    if chunk_ids is None and question_support_ids is None:
        return document_question_channel_scores(query_vectors, chunk_vectors, question_vectors,
            chunk_document_ids=chunk_document_ids, question_document_ids=question_document_ids,
            beta=beta, target_documents=target_documents)
    if chunk_ids is None or question_support_ids is None:
        raise ValueError("chunk_ids and question_support_ids must be supplied together")
    beta = weight(beta, "beta")
    queries = normalize_rows(query_vectors)
    chunks = normalize_rows(chunk_vectors, dimensions=queries.shape[1])
    questions = normalize_rows(question_vectors, dimensions=queries.shape[1])
    owners = identifiers(chunk_document_ids, len(chunks), "chunk_document_ids")
    question_owners = identifiers(question_document_ids, len(questions), "question_document_ids")
    documents = ownership(owners, question_owners, target_documents)
    if len(documents) < 2:
        raise ValueError("Question-channel margin requires at least two question-owning documents")
    links = support_links(chunk_ids, owners, question_owners, question_support_ids)
    question_scores = queries @ questions.T
    per_document = np.column_stack([
        question_scores[:, [i for i, owner in enumerate(question_owners) if owner == document]].max(axis=1)
        for document in documents
    ])
    best_owner = per_document.argmax(axis=1)
    best = per_document.max(axis=1)
    second = np.partition(per_document, -2, axis=1)[:, -2]
    document_index = {document: index for index, document in enumerate(documents)}
    scores = queries @ chunks.T
    for row, support in enumerate(links):
        if not support:
            continue
        owner = document_index[owners[row]]
        competitor = np.where(best_owner == owner, second, best)
        margin = question_scores[:, support].max(axis=1) - competitor
        with np.errstate(over="ignore"):
            scores[:, row] += beta * margin
    if not np.isfinite(scores).all():
        raise ValueError("Question-channel scores overflowed; reduce beta")
    return scores


def top_k(scores, candidate_ids: Sequence[str], k: int) -> list[str]:
    """Rank one score row by score descending, then string ID ascending.

    Candidate IDs must be unique. Asking for more than the available candidates
    returns all candidates; a missing candidate is never fabricated.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    try:
        values = np.asarray(scores, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Scores must be numeric") from exc
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("top_k requires a finite one-dimensional score row")
    ids = identifiers(candidate_ids, len(values), "candidate_ids")
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique")
    indices = sorted(range(len(values)), key=lambda i: (-values[i], ids[i]))
    return [ids[i] for i in indices[:k]]
