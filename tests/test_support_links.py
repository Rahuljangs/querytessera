import numpy as np
import pytest

from querytessera import cosine_scores, document_centroid, question_channel_scores, supported_centroid


def test_one_question_can_support_multiple_chunks_without_broadcasting_to_all_siblings():
    chunks = np.array([[1., 0.], [1., 0.], [3., 4.], [0., 2.]])
    questions = np.array([[0., 7.], [1., 0.]])
    result = supported_centroid(chunks, questions,
        chunk_ids=['a1', 'a2', 'a3', 'b1'], chunk_document_ids=['a', 'a', 'a', 'b'],
        question_document_ids=['a', 'a'], question_support_ids=[['a1', 'a2'], ['a2']], alpha=1.)
    np.testing.assert_allclose(result.vectors[:2], [[0., 1.], [2 ** -.5, 2 ** -.5]])
    np.testing.assert_array_equal(result.vectors[2:], chunks[2:])
    np.testing.assert_array_equal(chunks, [[1., 0.], [1., 0.], [3., 4.], [0., 2.]])
    assert result.supported_chunk_ids == ('a1', 'a2') and result.question_counts == (1, 2)
    assert result.chunk_ids == ('a1', 'a2', 'a3', 'b1')
    broadcast = document_centroid(chunks, questions,
        chunk_document_ids=['a', 'a', 'a', 'b'], question_document_ids=['a', 'a'], alpha=1.)
    assert not np.array_equal(result.vectors[0], broadcast.vectors[0])
    assert not np.array_equal(result.vectors[2], broadcast.vectors[2])


@pytest.mark.parametrize('links', [[['unknown'], ['b1']], [['b1'], ['b1']],
    [['a1', 'a1'], ['b1']], [[], ['b1']], [['a1']], ['a1', ['b1']]])
def test_invalid_missing_cross_document_or_duplicate_support_links_fail(links):
    with pytest.raises(ValueError):
        supported_centroid([[1., 0.], [0., 1.]], [[0., 1.], [1., 0.]],
            chunk_ids=['a1', 'b1'], chunk_document_ids=['a', 'b'],
            question_document_ids=['a', 'b'], question_support_ids=links)


def test_supported_centroid_rejects_duplicate_chunk_identity_and_zero_blend():
    with pytest.raises(ValueError, match='globally unique'):
        supported_centroid([[1., 0.], [1., 0.]], [[0., 1.]],
            chunk_ids=['same', 'same'], chunk_document_ids=['a', 'a'],
            question_document_ids=['a'], question_support_ids=[['same']])
    with pytest.raises(ValueError, match='Zero vectors'):
        supported_centroid([[1., 0.]], [[-1., 0.]],
            chunk_ids=['a1'], chunk_document_ids=['a'], question_document_ids=['a'], question_support_ids=[['a1']])


def test_channel_own_maximum_uses_only_cited_chunks_and_competitor_uses_other_documents():
    chunks = np.array([[0., 1.], [0., 1.], [2., 0.], [0., 1.], [0., 2.]])
    questions = [[.2, np.sqrt(.96)], [1., 0.], [.5, np.sqrt(.75)]]
    result = question_channel_scores([[1., 0.]], chunks, questions,
        chunk_ids=['a1', 'a2', 'a3', 'b1', 'c1'], chunk_document_ids=['a', 'a', 'a', 'b', 'c'],
        question_document_ids=['a', 'a', 'b'], question_support_ids=[['a1', 'a2'], ['a2'], ['b1']], beta=2.)
    baseline = cosine_scores([[1., 0.]], chunks)
    np.testing.assert_allclose(result - baseline, [[-.6, 1., 0., -1., 0.]])
    np.testing.assert_array_equal(result[:, [2, 4]], baseline[:, [2, 4]])
    broadcast = question_channel_scores([[1., 0.]], chunks, questions,
        chunk_document_ids=['a', 'a', 'a', 'b', 'c'], question_document_ids=['a', 'a', 'b'], beta=2.)
    assert result[0, 0] != broadcast[0, 0] and result[0, 2] != broadcast[0, 2]


def test_supported_channel_needs_both_link_fields_and_an_other_document_bank():
    with pytest.raises(ValueError, match='supplied together'):
        question_channel_scores([[1., 0.]], [[1., 0.]], [[1., 0.]],
            chunk_document_ids=['a'], question_document_ids=['a'], chunk_ids=['a1'])
    with pytest.raises(ValueError, match='at least two'):
        question_channel_scores([[1., 0.]], [[1., 0.]], [[1., 0.]],
            chunk_ids=['a1'], chunk_document_ids=['a'], question_document_ids=['a'], question_support_ids=[['a1']])
