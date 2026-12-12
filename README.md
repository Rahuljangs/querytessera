# QueryTessera

**Give a document the questions that lead back to its evidence.**

QueryTessera is a small research toolkit for **query-aware retrieval**. The technique generates additional views of a document in the language of likely information needs, then uses those views to change how source chunks compete in vector search. This repository includes the numerical methods, a generation prompt and a fictional offline demo; connect your own generator and embedding provider for real documents.

**[Try the offline demo](#run-the-reference-implementation) · [Architecture](docs/architecture.md) · [Results and limits](docs/results.md) · [Download the research package](https://github.com/Rahuljangs/querytessera/releases/tag/v0.1.0)**

Private research preview. Repository access is required to view or download this package. The included demo needs no API key or paid service.

The key distinction is **ownership versus support**: a question belongs to a document, but only particular chunks may answer it. Keeping that distinction made a measurable difference in our private sales presentation PDF experiments.

<img src="assets/retrieval-results.svg" alt="On 400 fresh synthetic queries, top-six cited-support hits were 147 for flat cosine, 351 for document averaging, 361 for support-linked averaging, and 349 for a separate question channel. These are private retrieval observations, not human answer-accuracy scores." width="1100">

## What worked

| Controlled comparison | Flat cosine | QueryTessera variant | What was measured |
| --- | ---: | ---: | --- |
| Fresh synthetic questions, 400 cases | 147/400 · 36.75% | **361/400 · 90.25%** | Cited supporting chunk in the top six; support-linked averaging |
| Same fresh questions, document-level blend | 147/400 · 36.75% | **351/400 · 87.75%** | Same metric; one query centroid broadcast to each document's chunks |
| Local assistant, 60 answerable cases | 43/60 · 71.67% | **58/60 · 96.67%** | AI-judged strict answer success; support-linked averaging |

The strongest fresh-query retrieval gain was **+53.5 percentage points**, with **215 paired gains and one loss**. The assistant comparison had **15 paired gains and no losses** on its 60 primary cases.

These are **author-reported local observations**, verified against retained experiment artifacts. The 400 questions were generated after the index transformation was frozen, but they concern the **same ten augmented PDFs**; different wording does not establish independent topics or unseen-document generalization. All **9,599 candidate chunks** remained in the search. The assistant suite was synthetic, locally run and AI-judged, not a production or human-certified accuracy estimate.

There are meaningful boundaries. Averaging displaced evidence from untouched documents. A separate question channel reduced those regressions and improved first-place evidence, while losing some top-six coverage. On **BEIR SciFact**, flat cosine remained the best nDCG@10 arm. See the [complete results and regressions](docs/results.md).

## The idea in one minute

![QueryTessera: generate source-grounded query views, link them to supporting chunks, compare blended vectors or a separate question channel, and retrieve original evidence.](docs/diagrams/architecture.svg)

1. **Understand the document.** Identify its purpose, audience tasks and material conditions.
2. **Generate likely queries.** Match the task's query style using training data, while grounding each view in source evidence.
3. **Attach the views precisely.** Compare document-wide broadcasting with per-chunk evidence links.
4. **Retrieve with one of two mechanisms.** Blend vectors during indexing, or combine source cosine with a separate contrastive query score.
5. **Measure both gains and displacement.** Check the augmented documents, untouched documents and actual assistant answers separately.

For support-linked averaging:

```text
query_centroid(chunk) = normalize(mean(normalize(linked_query_vectors)))
new_chunk_vector     = normalize((1 − alpha) × normalize(source_vector)
                                + alpha × query_centroid(chunk))
```

The private experiment used `alpha = 0.5`. No-support chunks keep their original vectors. The synthetic questions guide retrieval; the assistant still receives original source evidence.

For the separate channel, preserve the source vectors and add a margin between the best supporting query-view match and the best query-view match from another document. This keeps distinct views instead of compressing them all into one centroid. [Exact formulas and tradeoffs →](docs/architecture.md)

## Run the reference implementation

Python 3.10 or newer:

```bash
git clone https://github.com/Rahuljangs/querytessera.git
cd querytessera
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/demo.py
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. GitHub authentication is required to clone this private repository; downloading and extracting the release ZIP is an alternative.

The demo uses **fictional hand-authored vectors**, makes no network calls and requires no model key. It demonstrates the numerical plumbing; it does not reproduce the private or public benchmark scores.

The package provides:

- `document_centroid`: broadcast each document's query centroid to its chunks.
- `supported_centroid`: blend only the questions explicitly supported by each chunk.
- `question_channel_scores`: score a separate support-linked channel when support IDs are supplied.
- `document_question_channel_scores`: an explicit document-wide channel convenience variant.
- `cosine_scores`, `top_k`, `evaluate_retrieval`: an exact baseline, deterministic ranking and explicit-label metrics.

See the [complete fictional example](examples/demo.py) for input shapes and support links. The implementation is deliberately small and provider-neutral. Supply your own authorized sources, generation/embedding provider and vector storage. It has no ingestion service, database connector or production assistant integration.

## Explore the research

- [Architecture](docs/architecture.md): mechanisms, equations, support links and integration boundaries.
- [Results](docs/results.md): retrieval, downstream answers, hard filtering, evidence selection and public transfer.
- [Evaluation](docs/evaluation.md): how to freeze a fair comparison and distinguish retrieval from answer quality.
- [Generation template](prompts/generate-query-views.md): a generic source-grounded prompt for future experiments.
- [Related work](docs/related-work.md): Doc2Query, HyDE, ColBERT and RAPTOR.
- [Aggregate data](results/): machine-readable counts, paired comparisons and limitations.
- [Release notes](docs/release-notes.md): confidentiality, reproducibility, cost and licensing scope.
- [Contribution guide](CONTRIBUTING.md) and [data boundaries](SECURITY.md): how to extend the research without including restricted material.

The private documents, generated private questions, answers, traces and embeddings are withheld. The code is a newly written reference implementation; the historical proprietary harness is not distributed. No software license has been assigned yet.

## Why “QueryTessera”?

A **tessera** is one piece of a mosaic. Each grounded query view reveals one useful facet of a document; its support links point back to the source that makes that facet meaningful.

The project is an evidence-backed application study, with clear conceptual predecessors. Its contribution is the measured comparison of document-level intent, chunk-level support and separate query scoring—not a claim of universal superiority or scientific priority.
