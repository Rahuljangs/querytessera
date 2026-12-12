import math
import pytest

from querytessera import evaluate_retrieval


def test_metrics_use_explicit_graded_judgments():
    result = evaluate_retrieval({'q': ['low', 'high']}, {'q': {'high': 3, 'low': 1}}, k=2)
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert result['mean'] == pytest.approx({'hit': 1., 'recall': 1., 'mrr': 1., 'ndcg': expected}, rel=1e-12, abs=1e-15)
    assert result['query_count'] == 1


def test_missing_query_rankings_and_missing_gold_count_as_zero():
    result = evaluate_retrieval({'first': ['unjudged']}, {'first': {'missing-gold': 1}, 'second': {'gold': 1}}, 6)
    assert result['missing_queries'] == ['second']
    assert result['mean'] == dict.fromkeys(('hit', 'recall', 'mrr', 'ndcg'), 0.)
    assert result['query_count'] == 2


def test_missing_queries_stay_in_macro_denominator():
    result = evaluate_retrieval({'first': ['gold']}, {'first': {'gold': 1}, 'second': {'gold': 1}}, 1)
    assert result['mean'] == dict.fromkeys(('hit', 'recall', 'mrr', 'ndcg'), .5)


def test_recall_denominator_includes_gold_beyond_cutoff_and_absent_from_rankings():
    result = evaluate_retrieval({'q': ['unjudged', 'one', 'two']}, {'q': {'one': 1, 'two': 1, 'three': 1}}, 2)
    values = result['per_query']['q']
    assert values['hit'] == 1 and values['recall'] == pytest.approx(1 / 3) and values['mrr'] == .5


def test_gold_outside_cutoff_is_not_a_hit():
    result = evaluate_retrieval({'q': ['unjudged', 'gold']}, {'q': {'gold': 1}}, 1)
    assert result['mean'] == dict.fromkeys(('hit', 'recall', 'mrr', 'ndcg'), 0.)


def test_no_positive_labels_is_explicit_zero_and_ids_may_match_queries():
    result = evaluate_retrieval({'q': ['q'], 'empty': ['other']}, {'q': {'q': 1}, 'empty': {'other': 0}}, 1)
    assert result['per_query']['q']['hit'] == 1
    assert result['per_query']['empty']['ndcg'] == 0
    assert result['mean']['hit'] == .5


@pytest.mark.parametrize('rankings,qrels', [({'extra': ['x']}, {'q': {'x': 1}}),
    ({'q': ['x', 'x']}, {'q': {'x': 1}}), ({'q': 'x'}, {'q': {'x': 1}}),
    ({'q': ['x']}, {'q': {'x': -1}}), ({'q': ['x']}, {'q': {'x': float('nan')}}),
    ({'q': ['x']}, {'q': {'x': True}}), ({}, {})])
def test_invalid_or_implicit_judgments_are_rejected(rankings, qrels):
    with pytest.raises(ValueError): evaluate_retrieval(rankings, qrels)


def test_perfect_ranking_with_huge_finite_grades_has_unit_ndcg():
    result = evaluate_retrieval({'q': ['a', 'b', 'c']},
                                {'q': {'a': 1e308, 'b': 1e308, 'c': 1e308}}, 3)
    assert result['mean'] == dict.fromkeys(('hit', 'recall', 'mrr', 'ndcg'), 1.)


def test_ndcg_preserves_linear_gain_ratios_at_extreme_scales():
    ranking = {'q': ['unjudged', 'low', 'high']}
    labels = {'high': 4., 'medium': 2., 'low': 1., 'zero': 0.}
    expected = evaluate_retrieval(ranking, {'q': labels}, 3)['mean']
    for scale in (4e307, 1e-308):
        scaled = {document: grade * scale for document, grade in labels.items()}
        actual = evaluate_retrieval(ranking, {'q': scaled}, 3)['mean']
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert all(math.isfinite(value) for value in actual.values())
