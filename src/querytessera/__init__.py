"""Offline reference operations for document-owned question embeddings."""

from .metrics import evaluate_retrieval
from .index import Chunk, QueryView, SearchHit, QueryTesseraIndex
from .ranking import cosine_scores, document_question_channel_scores, question_channel_scores, top_k
from .vectors import CentroidResult, SupportedCentroidResult, document_centroid, normalize_rows, supported_centroid

__all__ = [
    "Chunk", "QueryView", "SearchHit", "QueryTesseraIndex",
    "CentroidResult", "SupportedCentroidResult", "cosine_scores", "document_centroid",
    "document_question_channel_scores", "evaluate_retrieval", "normalize_rows",
    "question_channel_scores", "supported_centroid", "top_k",
]
