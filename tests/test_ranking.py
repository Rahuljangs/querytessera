import numpy as np
import pytest

from querytessera import cosine_scores, document_question_channel_scores, question_channel_scores, top_k


def test_flat_cosine_is_magnitude_invariant():
    np.testing.assert_allclose(cosine_scores([[3., 0.], [0., 2.]], [[9., 0.], [0., -7.]]), [[1., 0.], [0., -1.]])


def test_question_margin_applies_to_siblings_and_keeps_non_targets_flat():
    queries = np.array([[1., 0.], [0., 1.]])
    chunks = np.array([[0., 1.], [0., 1.], [0., 1.], [2., 0.]])
    questions = np.array([[1., 0.], [.6, .8], [0., 1.]])
    before = chunks.copy()
    result = question_channel_scores(queries, chunks, questions,
        chunk_document_ids=['kite', 'kite', 'bread', 'clock'],
        question_document_ids=['kite', 'kite', 'bread'], beta=2.)
    baseline = cosine_scores(queries, chunks)
    np.testing.assert_allclose(result - baseline, [[2., 2., -2., 0.], [-.4, -.4, .4, 0.]], atol=1e-12)
    np.testing.assert_array_equal(result[:, 3], baseline[:, 3])
    np.testing.assert_array_equal(chunks, before)
    assert result.shape == baseline.shape  # no hard candidate filter


def test_competitor_excludes_all_questions_owned_by_the_current_document():
    questions = [[1., 0.], [.9, np.sqrt(.19)], [.2, np.sqrt(.96)], [-.5, np.sqrt(.75)]]
    result = question_channel_scores([[1., 0.]], [[0., 1.]] * 3, questions,
        chunk_document_ids=['a', 'b', 'c'], question_document_ids=['a', 'a', 'b', 'c'])
    np.testing.assert_allclose(result, [[.8, -.8, -1.5]])


def test_tied_document_maxima_have_zero_margin_for_both_owners():
    result = question_channel_scores([[1., 0.]], [[0., 1.], [0., 1.]], [[1., 0.], [1., 0.]],
        chunk_document_ids=['a', 'b'], question_document_ids=['a', 'b'])
    np.testing.assert_array_equal(result, [[0., 0.]])


def test_single_owner_cannot_provide_an_other_document_maximum():
    with pytest.raises(ValueError, match='at least two'):
        question_channel_scores([[1., 0.]], [[1., 0.]], [[1., 0.]],
            chunk_document_ids=['a'], question_document_ids=['a'])


@pytest.mark.parametrize('beta', [-1, True, np.nan, np.inf])
def test_invalid_margin_weights_fail(beta):
    with pytest.raises(ValueError, match='beta'):
        question_channel_scores([[1., 0.]], [[1., 0.], [0., 1.]], [[1., 0.], [0., 1.]],
            chunk_document_ids=['a', 'b'], question_document_ids=['a', 'b'], beta=beta)


def test_beta_zero_reproduces_flat_scores():
    queries, chunks, questions = [[1., 2.]], [[2., 3.], [1., 5.]], [[1., 0.], [0., 1.]]
    result = question_channel_scores(queries, chunks, questions,
        chunk_document_ids=['a', 'b'], question_document_ids=['a', 'b'], beta=0)
    np.testing.assert_array_equal(result, cosine_scores(queries, chunks))


def test_top_k_has_declared_id_tie_order_and_no_synthetic_padding():
    assert top_k([.5, .5, .7], ['z', 'a', 'm'], 2) == ['m', 'a']
    assert top_k([.5, .5], ['z', 'a'], 20) == ['a', 'z']
    assert top_k([], [], 2) == []


@pytest.mark.parametrize('scores,ids,k', [([1, 2], ['a', 'a'], 1), ([np.nan], ['a'], 1),
    ([[1, 2]], ['a'], 1), ([1], ['a'], 0), ([1], ['a'], True), ([1, 2], ['a'], 1)])
def test_ranking_rejects_ambiguous_or_invalid_inputs(scores, ids, k):
    with pytest.raises(ValueError): top_k(scores, ids, k)


def test_dimensions_are_checked_before_dot_products():
    with pytest.raises(ValueError, match='dimensions'): cosine_scores([[1, 0]], [[1, 0, 0]])


@pytest.mark.parametrize('variant', ['document', 'fallback', 'supported'])
def test_finite_beta_overflow_is_rejected_consistently(variant):
    scorer = document_question_channel_scores if variant == 'document' else question_channel_scores
    kwargs = dict(chunk_document_ids=['a', 'b'], question_document_ids=['a', 'b'],
                  beta=np.finfo(np.float64).max)
    if variant == 'supported':
        kwargs.update(chunk_ids=['a1', 'b1'], question_support_ids=[['a1'], ['b1']])
    with np.errstate(over='raise'):
        with pytest.raises(ValueError, match='scores overflowed'):
            scorer([[1., 0.]], [[0., 1.], [0., 1.]], [[1., 0.], [-1., 0.]], **kwargs)
        # A huge weight is still valid when the actual margins are zero.
        result = scorer([[1., 0.]], [[0., 1.], [0., 1.]], [[1., 0.], [1., 0.]], **kwargs)
    np.testing.assert_array_equal(result, [[0., 0.]])
