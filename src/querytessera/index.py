"""Small in-memory retrieval API returning original source evidence."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Sequence
import numpy as np

from ._validation import identifiers, support_links, weight
from .vectors import normalize_rows, supported_centroid
from .ranking import cosine_scores, top_k


@dataclass(frozen=True)
class Chunk:
    """Original evidence. IDs are global within one index."""
    id: str
    document_id: str
    text: str


@dataclass(frozen=True)
class QueryView:
    """Caller-generated question and its explicit supporting source chunks."""
    text: str
    document_id: str
    support_ids: tuple[str, ...]


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class QueryTesseraIndex:
    """Exact cosine search over support-linked blended vectors.

    This index is in-memory and O(number of chunks) per query. It does not
    generate questions or verify their factual support. Embeddings for source,
    generated questions and live queries must come from the same vector space.
    """

    def __init__(self, chunks: Sequence[Chunk], chunk_vectors, *,
                 views: Sequence[QueryView] = (), view_vectors=None,
                 alpha: float = 0.5):
        self._chunks = tuple(chunks)
        if not self._chunks or any(not isinstance(c, Chunk) for c in self._chunks):
            raise ValueError("chunks must be a nonempty sequence of Chunk objects")
        self._ids = identifiers([c.id for c in self._chunks], len(self._chunks), "chunk IDs")
        identifiers([c.document_id for c in self._chunks], len(self._chunks), "document IDs")
        if len(set(self._ids)) != len(self._ids):
            raise ValueError("chunk IDs must be globally unique")
        if any(not isinstance(c.text, str) or not c.text.strip() for c in self._chunks):
            raise ValueError("source text must be nonempty")
        source = normalize_rows(chunk_vectors)
        if len(source) != len(self._chunks):
            raise ValueError("one vector is required per chunk")
        views = tuple(views)
        if any(not isinstance(v, QueryView) or not isinstance(v.text, str) or not v.text.strip() for v in views):
            raise ValueError("views must contain QueryView objects with nonempty text")
        alpha = weight(alpha, "alpha", maximum=1)
        if views:
            if view_vectors is None:
                raise ValueError("view_vectors are required when views are supplied")
            source = supported_centroid(source, view_vectors,
                chunk_ids=self._ids,
                chunk_document_ids=[c.document_id for c in self._chunks],
                question_document_ids=[v.document_id for v in views],
                question_support_ids=[v.support_ids for v in views], alpha=alpha).vectors
        elif view_vectors is not None:
            raise ValueError("view_vectors require views")
        self._vectors = normalize_rows(source)
        self._rows = {chunk_id: i for i, chunk_id in enumerate(self._ids)}

    @classmethod
    def from_texts(cls, chunks: Sequence[Chunk], views: Sequence[QueryView], *,
                   embed: Callable[[list[str]], Sequence[Sequence[float]]],
                   alpha: float = 0.5) -> QueryTesseraIndex:
        """Call your embedding function once; it must return one row per text.

        External calls, batching, credentials and provider costs belong to the
        caller. No text is sent anywhere unless your supplied function does so.
        """
        chunks, views = tuple(chunks), tuple(views)
        if not chunks or any(not isinstance(c, Chunk) for c in chunks):
            raise ValueError("chunks must be a nonempty sequence of Chunk objects")
        if any(not isinstance(c.text, str) or not c.text.strip() for c in chunks):
            raise ValueError("source text must be nonempty")
        if any(not isinstance(v, QueryView) or not isinstance(v.text, str) or not v.text.strip() for v in views):
            raise ValueError("views must contain QueryView objects with nonempty text")
        ids = identifiers([c.id for c in chunks], len(chunks), "chunk IDs")
        owners = identifiers([c.document_id for c in chunks], len(chunks), "document IDs")
        question_owners = identifiers([v.document_id for v in views], len(views), "question document IDs")
        support_links(ids, owners, question_owners, [v.support_ids for v in views])
        alpha = weight(alpha, "alpha", maximum=1)
        vectors = normalize_rows(embed([c.text for c in chunks] + [v.text for v in views]))
        if len(vectors) != len(chunks) + len(views):
            raise ValueError("embed must return one vector per text in input order")
        return cls(chunks, vectors[:len(chunks)], views=views,
                   view_vectors=vectors[len(chunks):] if views else None, alpha=alpha)

    def search(self, query_vector, *, k: int = 5) -> list[SearchHit]:
        """Rank a single 1-D query vector and return the original chunks."""
        vector = np.asarray(query_vector, dtype=float)
        if vector.ndim != 1:
            raise ValueError("search requires one one-dimensional query vector")
        scores = cosine_scores(vector[None, :], self._vectors)[0]
        ranked = top_k(scores, self._ids, k)
        return [SearchHit(self._chunks[self._rows[i]], float(scores[self._rows[i]])) for i in ranked]
