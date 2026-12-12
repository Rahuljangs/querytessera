import numpy as np
import pytest

from querytessera import document_centroid, normalize_rows


def test_normalization_returns_unit_copy_and_handles_large_finite_values():
    source = np.array([[3., 4.], [1e308, 1e308]])
    before = source.copy()
    result = normalize_rows(source, dimensions=2)
    np.testing.assert_allclose(result, [[.6, .8], [2 ** -.5, 2 ** -.5]])
    np.testing.assert_array_equal(source, before)
    assert not np.shares_memory(source, result)


@pytest.mark.parametrize('values', [[], [1., 2.], [[1], [1, 2]], [[0., 0.]],
                                    [[np.nan, 1]], [[1, np.inf]], [['not numeric']]])
def test_invalid_vectors_fail_explicitly(values):
    with pytest.raises(ValueError): normalize_rows(values)


def test_dimension_mismatch_is_not_silently_padded():
    with pytest.raises(ValueError, match='dimensions'): normalize_rows([[1, 2]], dimensions=3)


def test_own_document_centroid_is_inherited_by_every_sibling_chunk():
    chunks = np.array([[1., 0.], [0., 1.], [3., 4.]])
    questions = np.array([[7., 0.], [2., 0.]])
    original_chunks, original_questions = chunks.copy(), questions.copy()
    result = document_centroid(chunks, questions,
        chunk_document_ids=['kite', 'kite', 'clock'], question_document_ids=['kite', 'kite'], alpha=.5)
    np.testing.assert_allclose(result.vectors[:2], [[1., 0.], [2 ** -.5, 2 ** -.5]])
    np.testing.assert_array_equal(result.vectors[2], chunks[2])
    assert result.document_ids == ('kite',)
    assert result.chunk_document_ids == ('kite', 'kite', 'clock')
    assert result.question_counts == (2,)
    np.testing.assert_array_equal(chunks, original_chunks)
    np.testing.assert_array_equal(questions, original_questions)


def test_questions_are_normalized_before_averaging_and_owners_are_explicit():
    result = document_centroid([[0., 1.], [1., 0.], [0., 1.]],
        [[1., 0.], [0., 1.], [0., 100.]],
        chunk_document_ids=['bread', 'kite', 'bread'], question_document_ids=['kite', 'bread', 'kite'], alpha=1.)
    assert result.document_ids == ('bread', 'kite')
    assert result.question_counts == (1, 2)
    np.testing.assert_allclose(result.centroids, [[0., 1.], [2 ** -.5, 2 ** -.5]])
    np.testing.assert_allclose(result.vectors, [[0., 1.], [2 ** -.5, 2 ** -.5], [0., 1.]])


@pytest.mark.parametrize('alpha', [-.01, 1.01, np.nan, np.inf, True])
def test_invalid_alpha_is_rejected(alpha):
    with pytest.raises(ValueError, match='alpha'):
        document_centroid([[1., 0.]], [[0., 1.]], chunk_document_ids=['x'], question_document_ids=['x'], alpha=alpha)


def test_alpha_endpoints_and_readonly_inputs():
    source = np.array([[4., 0.]]); source.flags.writeable = False
    query = np.array([[0., 3.]]); query.flags.writeable = False
    for alpha, expected in ((0., [[1., 0.]]), (1., [[0., 1.]])):
        result = document_centroid(source, query, chunk_document_ids=['x'], question_document_ids=['x'], alpha=alpha)
        np.testing.assert_allclose(result.vectors, expected)


def test_cancelling_question_mean_does_not_invent_a_centroid():
    with pytest.raises(ValueError, match='Zero vectors'):
        document_centroid([[0., 1.]], [[1., 0.], [-1., 0.]],
            chunk_document_ids=['x'], question_document_ids=['x', 'x'])


def test_antipodal_zero_blend_fails_instead_of_returning_nan():
    with pytest.raises(ValueError, match='Zero vectors'):
        document_centroid([[1., 0.]], [[-1., 0.]], chunk_document_ids=['x'], question_document_ids=['x'], alpha=.5)


@pytest.mark.parametrize('owners,targets', [(['unknown'], None), (['a'], ['a', 'b']),
    (['a', 'b'], ['a']), (['a'], ['a', 'a']), (['a'], 'a')])
def test_missing_or_excess_owner_coverage_is_never_silently_dropped(owners, targets):
    with pytest.raises(ValueError):
        document_centroid([[1., 0.], [0., 1.]], [[1., 0.]] * len(owners),
            chunk_document_ids=['a', 'b'], question_document_ids=owners, target_documents=targets)


def test_owner_row_count_must_match_vectors():
    with pytest.raises(ValueError, match='chunk_document_ids'):
        document_centroid([[1., 0.], [0., 1.]], [[1., 0.]], chunk_document_ids=['a'], question_document_ids=['a'])
