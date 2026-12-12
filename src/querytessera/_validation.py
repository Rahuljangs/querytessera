"""Input contracts shared by the public mathematical operations."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Real
import math


def identifiers(values: Sequence[str], count: int, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be one identifier per vector row")
    result = tuple(values)
    if len(result) != count or any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{name} must contain {count} nonempty string identifiers")
    return result


def weight(value: float, name: str, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    if value < 0 or maximum is not None and value > maximum:
        raise ValueError(f"{name} is outside its permitted range")
    return float(value)


def ownership(chunk_ids: tuple[str, ...], question_ids: tuple[str, ...],
              targets: Iterable[str] | None) -> tuple[str, ...]:
    """Return target owners in first source-row order, without implicit drops."""
    available, question_owners = set(chunk_ids), set(question_ids)
    if not question_owners <= available:
        raise ValueError("A question owner has no corresponding source document")
    if targets is None:
        requested = question_owners
    else:
        if isinstance(targets, (str, bytes)):
            raise ValueError("target_documents must be a collection of document IDs")
        values = tuple(targets)
        if any(not isinstance(value, str) or not value.strip() for value in values) or len(set(values)) != len(values):
            raise ValueError("target_documents contains invalid or duplicate document IDs")
        requested = set(values)
        if not requested <= available:
            raise ValueError("A target document has no source chunks")
        if requested != question_owners:
            raise ValueError("Target documents and question owners must match exactly; question coverage is incomplete or excessive")
    return tuple(dict.fromkeys(owner for owner in chunk_ids if owner in requested))


def support_links(chunk_ids: Sequence[str], chunk_owners: tuple[str, ...],
                  question_owners: tuple[str, ...], links: Sequence[Sequence[str]]) -> tuple[list[int], ...]:
    """Map each source row to its explicitly supporting question rows."""
    ids = identifiers(chunk_ids, len(chunk_owners), "chunk_ids")
    if len(set(ids)) != len(ids):
        raise ValueError("chunk_ids must be globally unique")
    if isinstance(links, (str, bytes)) or len(links) != len(question_owners):
        raise ValueError("question_support_ids must have one support list per question")
    row_by_id = {chunk_id: row for row, chunk_id in enumerate(ids)}
    result = tuple([] for _ in ids)
    for question, (owner, support) in enumerate(zip(question_owners, links)):
        if isinstance(support, (str, bytes)):
            raise ValueError("Each question support list must be a sequence of chunk IDs")
        support = tuple(support)
        if not support or any(not isinstance(chunk_id, str) or chunk_id not in row_by_id for chunk_id in support):
            raise ValueError("Every question needs at least one known supporting chunk")
        if len(set(support)) != len(support):
            raise ValueError("A question cannot list the same supporting chunk twice")
        for chunk_id in support:
            row = row_by_id[chunk_id]
            if chunk_owners[row] != owner:
                raise ValueError("A supporting chunk must belong to its question's document")
            result[row].append(question)
    return result
