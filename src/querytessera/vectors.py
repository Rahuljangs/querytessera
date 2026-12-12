"""Pure vector transformations with explicit source-document ownership."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import numpy as np

from ._validation import identifiers, ownership, support_links, weight


def normalize_rows(values, *, dimensions: int | None = None) -> np.ndarray:
    """Return a float64 unit-vector copy of a nonempty finite 2-D matrix.

    Zero rows and dimensional mismatches are errors. Scaling before computing
    norms avoids unnecessary overflow for large but finite coordinates.
    """
    try:
        matrix = np.array(values, dtype=np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("Vectors must form a rectangular numeric matrix") from exc
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("Vectors must be a nonempty two-dimensional matrix")
    if dimensions is not None:
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError("dimensions must be a positive integer")
        if matrix.shape[1] != dimensions:
            raise ValueError("Vector dimensions do not match")
    if not np.isfinite(matrix).all():
        raise ValueError("Vector coordinates must be finite")
    scales = np.max(np.abs(matrix), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError("Zero vectors cannot be normalized")
    matrix /= scales
    matrix /= np.sqrt(np.sum(matrix * matrix, axis=1, keepdims=True))
    return matrix


@dataclass(frozen=True)
class CentroidResult:
    """Transformed rows and their document centroids in explicit source order."""
    vectors: np.ndarray
    centroids: np.ndarray
    document_ids: tuple[str, ...]
    chunk_document_ids: tuple[str, ...]
    question_counts: tuple[int, ...]
    alpha: float


@dataclass(frozen=True)
class SupportedCentroidResult:
    """Per-supported-chunk centroids; all source rows retain original ordering."""
    vectors: np.ndarray
    centroids: np.ndarray
    chunk_ids: tuple[str, ...]
    chunk_document_ids: tuple[str, ...]
    supported_chunk_ids: tuple[str, ...]
    question_counts: tuple[int, ...]
    alpha: float


def supported_centroid(chunk_vectors, question_vectors, *,
                       chunk_ids: Sequence[str], chunk_document_ids: Sequence[str],
                       question_document_ids: Sequence[str],
                       question_support_ids: Sequence[Sequence[str]],
                       alpha: float = .5) -> SupportedCentroidResult:
    """Blend a chunk only with questions explicitly citing that chunk.

    Each question can cite several chunks in its own document. Unsupported
    chunks are copied unchanged, even when other chunks in their document have
    supporting questions. Support links are caller-supplied provenance, not
    automatic evidence verification. Inputs are never mutated.
    """
    alpha = weight(alpha, "alpha", maximum=1)
    source = normalize_rows(chunk_vectors)
    questions = normalize_rows(question_vectors, dimensions=source.shape[1])
    ids = identifiers(chunk_ids, len(source), "chunk_ids")
    owners = identifiers(chunk_document_ids, len(source), "chunk_document_ids")
    question_owners = identifiers(question_document_ids, len(questions), "question_document_ids")
    links = support_links(ids, owners, question_owners, question_support_ids)
    result = np.array(chunk_vectors, dtype=np.float64, copy=True)
    centroids, supported, counts = [], [], []
    for row, selected_questions in enumerate(links):
        if not selected_questions:
            continue
        centroid = normalize_rows(questions[selected_questions].mean(axis=0, keepdims=True))[0]
        result[row] = normalize_rows(((1 - alpha) * source[row] + alpha * centroid)[None, :])[0]
        centroids.append(centroid); supported.append(ids[row]); counts.append(len(selected_questions))
    return SupportedCentroidResult(result, np.asarray(centroids), ids, owners, tuple(supported), tuple(counts), alpha)


def document_centroid(chunk_vectors, question_vectors, *,
                      chunk_document_ids: Sequence[str],
                      question_document_ids: Sequence[str],
                      alpha: float = .5,
                      target_documents: Iterable[str] | None = None) -> CentroidResult:
    """Blend each target chunk with its own document's unit question centroid.

    centroid[d] = unit(mean(unit(questions owned by d)))
    target row = unit((1-alpha) * unit(source row) + alpha * centroid[d])

    Targets default to documents that own question rows. Non-target rows are
    copied unchanged; they remain candidates in subsequent cosine retrieval.
    An explicit target list must exactly match question-owner coverage. Neither
    input is mutated. Cancelling question means and antipodal zero blends fail
    explicitly instead of inventing a direction.
    """
    alpha = weight(alpha, "alpha", maximum=1)
    source = normalize_rows(chunk_vectors)
    questions = normalize_rows(question_vectors, dimensions=source.shape[1])
    owners = identifiers(chunk_document_ids, len(source), "chunk_document_ids")
    query_owners = identifiers(question_document_ids, len(questions), "question_document_ids")
    documents = ownership(owners, query_owners, target_documents)
    # Preserve non-target coordinates, including their original magnitudes.
    result = np.array(chunk_vectors, dtype=np.float64, copy=True)
    centroids, counts = [], []
    for document in documents:
        question_rows = [i for i, owner in enumerate(query_owners) if owner == document]
        centroid = normalize_rows(questions[question_rows].mean(axis=0, keepdims=True))[0]
        source_rows = [i for i, owner in enumerate(owners) if owner == document]
        blended = (1 - alpha) * source[source_rows] + alpha * centroid
        result[source_rows] = normalize_rows(blended)
        centroids.append(centroid)
        counts.append(len(question_rows))
    return CentroidResult(result, np.asarray(centroids), documents, owners, tuple(counts), alpha)
