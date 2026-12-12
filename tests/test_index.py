import numpy as np
import pytest
from querytessera import Chunk, QueryView, QueryTesseraIndex


def test_support_linked_search_returns_original_evidence():
    chunks = [Chunk("a", "doc1", "Original source A"), Chunk("b", "doc2", "Original source B")]
    original = np.array([[1., 0.], [.5, .5]])
    index = QueryTesseraIndex(chunks, original,
        views=[QueryView("Question pointing to A", "doc1", ("a",))], view_vectors=[[0, 1]], alpha=1)
    original[:] = -100  # caller mutation cannot corrupt the index
    assert index.search([0, 1], k=1)[0].chunk is chunks[0]
    assert index.search([0, 1], k=1)[0].score == pytest.approx(1)


def test_embedder_receives_text_once_and_returns_source():
    received = []
    def embed(texts):
        received.append(texts)
        return [[1., 0.], [0., 1.], [1., 0.]]
    index = QueryTesseraIndex.from_texts([Chunk("b", "d1", "Alpha"), Chunk("a", "d2", "Beta")],
        [QueryView("Which alpha?", "d1", ("b",))], embed=embed)
    assert received == [["Alpha", "Beta", "Which alpha?"]]
    assert index.search([1., 0.])[0].chunk.text == "Alpha"


def test_baseline_ties_and_invalid_query():
    index = QueryTesseraIndex([Chunk("b", "d", "B"), Chunk("a", "d", "A")], [[1, 0], [1, 0]])
    assert [h.chunk.id for h in index.search([1, 0])] == ["a", "b"]
    for query in ([[1, 0]], [0, 0], [float("nan"), 0], [1, 2, 3]):
        with pytest.raises(ValueError):
            index.search(query)


def test_cross_document_support_rejected():
    with pytest.raises(ValueError, match="belong"):
        QueryTesseraIndex([Chunk("a", "one", "A")], [[1, 0]],
            views=[QueryView("Question", "two", ("a",))], view_vectors=[[1, 0]])


def test_wrong_embedder_cardinality_rejected():
    with pytest.raises(ValueError, match="one vector per text"):
        QueryTesseraIndex.from_texts([Chunk("a", "d", "A")], [], embed=lambda texts: [[1, 0], [0, 1]])


def test_duplicate_ids_and_invalid_alpha_rejected():
    with pytest.raises(ValueError, match="unique"):
        QueryTesseraIndex([Chunk("a", "d", "A"), Chunk("a", "d", "B")], [[1, 0], [0, 1]])
    with pytest.raises(ValueError):
        QueryTesseraIndex([Chunk("a", "d", "A")], [[1, 0]], alpha=2)


def test_bad_metadata_never_invokes_embedding_provider():
    def embed(texts):
        pytest.fail("Invalid metadata must not incur an embedding call")
    with pytest.raises(ValueError):
        QueryTesseraIndex.from_texts([Chunk("a", "d", "A")],
            [QueryView("Question", "other", ("a",))], embed=embed)
    with pytest.raises(ValueError):
        QueryTesseraIndex.from_texts([Chunk("a", "d", "A")], [], embed=embed, alpha=2)
