"""Fictional hand-authored vectors: plumbing demonstration, not an experiment."""
import json
import numpy as np

from querytessera import cosine_scores, document_centroid, evaluate_retrieval, question_channel_scores, supported_centroid, top_k


def main():
    # Invented library topics. Coordinates are chosen by hand, not embeddings
    # from a model. There are two chunks per document, plus an untouched source.
    chunk_ids = ['kite-build', 'kite-repair', 'bread-mix', 'bread-bake', 'clock-notes']
    owners = ['kite', 'kite', 'bread', 'bread', 'clock']
    chunks = np.array([[1., .3, .1], [.8, .5, .1], [.2, 1., .1], [.4, .9, .1], [.1, .1, 1.]])
    questions = np.array([[1., .1, 0.], [.9, .2, 0.], [.1, 1., 0.], [.2, .9, 0.]])
    question_owners = ['kite', 'kite', 'bread', 'bread']
    supports = [['kite-build', 'kite-repair'], ['kite-repair'], ['bread-mix', 'bread-bake'], ['bread-bake']]
    query_ids = ['how-to-mend-a-paper-kite', 'how-to-time-a-bread-bake']
    queries = np.array([[1., .2, 0.], [.1, 1., .1]])
    transformed = document_centroid(chunks, questions, chunk_document_ids=owners,
        question_document_ids=question_owners, alpha=.5)
    supported = supported_centroid(chunks, questions, chunk_ids=chunk_ids, chunk_document_ids=owners,
        question_document_ids=question_owners, question_support_ids=supports, alpha=.5)
    scores = {
        'flat': cosine_scores(queries, chunks),
        'document_centroid': cosine_scores(queries, transformed.vectors),
        'supported_centroid': cosine_scores(queries, supported.vectors),
        'question_channel': question_channel_scores(queries, chunks, questions,
            chunk_document_ids=owners, question_document_ids=question_owners,
            chunk_ids=chunk_ids, question_support_ids=supports, beta=.5),
    }
    # Explicit fictional relevance labels, not automatically inferred from text.
    qrels = {query_ids[0]: {'kite-build': 1, 'kite-repair': 1},
             query_ids[1]: {'bread-mix': 1, 'bread-bake': 1}}
    output = {'notice': 'Hand-authored toy plumbing only; no measured retrieval improvement is claimed.', 'methods': {}}
    for name, matrix in scores.items():
        ranking = {qid: top_k(matrix[index], chunk_ids, 3) for index, qid in enumerate(query_ids)}
        output['methods'][name] = {'rankings': ranking, 'metrics_at_3': evaluate_retrieval(ranking, qrels, 3)['mean']}
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
