# QueryTessera

**Index each passage with the questions it can answer. Return the original text so readers can check the evidence.**

![QueryTessera blends a passage vector with questions it can answer, then retrieves the original text. Full-answer hits at five rose from 25 to 27 of 36, tying BM25.](https://raw.githubusercontent.com/Rahuljangs/querytessera/main/docs/diagrams/overview.svg)

QueryTessera is a small research toolkit for **query-aware retrieval**. Source-grounded questions provide additional views of a passage in the language of likely information needs, then change how source chunks compete in vector search. It returns original source evidence. The repository includes the numerical methods, a **runnable public notebook with real embeddings**, a generation prompt and a fictional offline demo.

**[Open the public notebook](https://colab.research.google.com/github/Rahuljangs/querytessera/blob/main/examples/techqa/querytessera_public_demo.ipynb) · [View its saved outputs](https://github.com/Rahuljangs/querytessera/blob/main/examples/techqa/querytessera_public_demo.ipynb) · [Architecture](https://github.com/Rahuljangs/querytessera/blob/main/docs/architecture.md) · [Results and limits](https://github.com/Rahuljangs/querytessera/blob/main/docs/results.md)**

Install with `pip install querytessera`. MIT licensed, provider-neutral, and usable offline with your own vectors. The included demo needs no API key or paid service.

The key distinction is **ownership versus support**: a question belongs to a document, but only particular chunks may answer it. Generated views change the vector representation; the retrieved evidence remains the original passage.

## Try a public case study without an API key

The [TechQA notebook](https://github.com/Rahuljangs/querytessera/blob/main/examples/techqa/querytessera_public_demo.ipynb) replays **real BGE-small embeddings**, 2,939 candidate chunks and 221 source-linked question views. On 36 held-out questions targeting augmented documents:

- Complete reference-answer span in the top five: dense **25/36**, QueryTessera **27/36**.
- At rank one: **15/36 → 19/36**, with five gains and one loss under the span metric.
- BM25 and the conventional dense/BM25 hybrid also score **27/36** at five; QueryTessera/BM25 scores **28/36**.
- Twelve untouched witnesses remain **11/12** for dense and QueryTessera.

![Frozen public TechQA scorecard, including lexical and hybrid baselines.](https://raw.githubusercontent.com/Rahuljangs/querytessera/main/assets/techqa-scorecard.svg)

This is **targeted augmentation of 48/496 documents**, not a full-corpus benchmark or answer-accuracy claim. The primary gain's 95% bootstrap interval is **0 to 13.9 percentage points**, including zero. Five test answers cross chunk boundaries and stay in the denominator. Some rank-one differences reflect incomplete span labels rather than a semantic answer improvement or regression.

The notebook recomputes every ranking, shows successful and failed cases, and optionally regenerates the embeddings locally. Its cached path needs no provider credentials. [Protocol, reproduction and audits →](https://github.com/Rahuljangs/querytessera/tree/main/examples/techqa)

## Can your index find its own evidence?

[Source Echo Audit](https://github.com/Rahuljangs/querytessera/tree/main/examples/source_echo)
adds a complementary diagnostic: query literal excerpts from every source chunk
and inspect whether the original or an overlapping chunk comes back. Its
[public notebook](https://github.com/Rahuljangs/querytessera/blob/main/examples/source_echo/source_echo_audit.ipynb)
replays real embeddings for 8,794 primary probes against all 2,939 candidates,
with dense, support-linked, document-wide and BM25 comparisons. It reports
changed and untouched evidence separately, alongside ranks and competing-source
margins. Source recoverability is deliberately distinct from human-question or
answer accuracy. [Read the evaluation ladder →](https://github.com/Rahuljangs/querytessera/blob/main/docs/evaluation.md)

## Historical private experiments

<img src="https://raw.githubusercontent.com/Rahuljangs/querytessera/main/assets/retrieval-results.svg" alt="On 400 fresh synthetic queries, top-six cited-support hits were 147 for flat cosine, 351 for document averaging, 361 for support-linked averaging, and 349 for a separate question channel. These are private retrieval observations, not human answer-accuracy scores." width="1100">

| Controlled comparison | Flat cosine | QueryTessera variant | What was measured |
| --- | ---: | ---: | --- |
| Fresh synthetic questions, 400 cases | 147/400 · 36.75% | **361/400 · 90.25%** | Cited supporting chunk in the top six; support-linked averaging |
| Same fresh questions, document-level blend | 147/400 · 36.75% | **351/400 · 87.75%** | Same metric; one query centroid broadcast to each document's chunks |
| Local assistant, 60 answerable cases | 43/60 · 71.67% | **58/60 · 96.67%** | AI-judged strict answer success; support-linked averaging |

The strongest fresh-query retrieval gain was **+53.5 percentage points**, with **215 paired gains and one loss**. The assistant comparison had **15 paired gains and no losses** on its 60 primary cases.

These are **author-reported local observations**, verified against retained experiment artifacts. The 400 questions were generated after the index transformation was frozen, but they concern the **same ten augmented PDFs**; different wording does not establish independent topics or unseen-document generalization. All **9,599 candidate chunks** remained in the search. The assistant suite was synthetic, locally run and AI-judged, not a production or human-certified accuracy estimate.

There are meaningful boundaries. Averaging displaced evidence from untouched documents. A separate question channel reduced those regressions and improved first-place evidence, while losing some top-six coverage. On **BEIR SciFact**, flat cosine remained the best nDCG@10 arm. See the [complete results and regressions](https://github.com/Rahuljangs/querytessera/blob/main/docs/results.md).

## The idea in one minute

![QueryTessera: generate source-grounded query views, link them to supporting chunks, compare blended vectors or a separate question channel, and retrieve original evidence.](https://raw.githubusercontent.com/Rahuljangs/querytessera/main/docs/diagrams/architecture.svg)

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

For the separate channel, preserve the source vectors and add a margin between the best supporting query-view match and the best query-view match from another document. This keeps distinct views instead of compressing them all into one centroid. [Exact formulas and tradeoffs →](https://github.com/Rahuljangs/querytessera/blob/main/docs/architecture.md)

## Install and retrieve original evidence

```bash
python -m pip install querytessera
```

```python
from querytessera import Chunk, QueryView, QueryTesseraIndex

chunks = [
    Chunk("battery", "manual", "The battery lasts eight hours."),
    Chunk("screen", "manual", "The display measures six inches."),
]
views = [QueryView("How long can I use it?", "manual", ("battery",))]
# Tiny fictional vectors: replace these with your embedding model's output.
index = QueryTesseraIndex(chunks, [[1, 0], [0, 1]],
                         views=views, view_vectors=[[1, 0]], alpha=0.5)
for hit in index.search([1, 0], k=1):
    print(hit.chunk.text, hit.score)
```

Use `QueryTesseraIndex.from_texts(chunks, views, embed=your_embedding_function)`
to embed source text and query views in one call. The function accepts a list of
strings and must return one vector per string in the same order. Embed live
queries with the same model. Query generation and factual support validation
remain your responsibility; the index always returns original evidence.
For models with different query and document instructions, encode those inputs
separately and pass their arrays to the constructor, as the public notebook does.

This exact, in-memory index suits experiments and small corpora. For larger
indexes, use the numerical transformations below with your own vector database.
The API is pre-1.0; pin a version for reproducible experiments.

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

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To use the library without cloning, run `python -m pip install querytessera`.

The demo uses **fictional hand-authored vectors**, makes no network calls and requires no model key. It demonstrates the numerical plumbing; it does not reproduce the private or public benchmark scores.

The package provides:

- `document_centroid`: broadcast each document's query centroid to its chunks.
- `supported_centroid`: blend only the questions explicitly supported by each chunk.
- `question_channel_scores`: score a separate support-linked channel when support IDs are supplied.
- `document_question_channel_scores`: an explicit document-wide channel convenience variant.
- `cosine_scores`, `top_k`, `evaluate_retrieval`: an exact baseline, deterministic ranking and explicit-label metrics.

See the [complete fictional example](https://github.com/Rahuljangs/querytessera/blob/main/examples/demo.py) for input shapes and support links. The implementation is deliberately small and provider-neutral. Supply your own authorized sources, generation/embedding provider and vector storage. It has no ingestion service, database connector or production assistant integration.

## Explore the research

- [Architecture](https://github.com/Rahuljangs/querytessera/blob/main/docs/architecture.md): mechanisms, equations, support links and integration boundaries.
- [Results](https://github.com/Rahuljangs/querytessera/blob/main/docs/results.md): retrieval, downstream answers, hard filtering, evidence selection and public transfer.
- [Evaluation](https://github.com/Rahuljangs/querytessera/blob/main/docs/evaluation.md): how to freeze a fair comparison and distinguish retrieval from answer quality.
- [Generation template](https://github.com/Rahuljangs/querytessera/blob/main/prompts/generate-query-views.md): a generic source-grounded prompt for future experiments.
- [Related work](https://github.com/Rahuljangs/querytessera/blob/main/docs/related-work.md): Doc2Query, HyDE, ColBERT and RAPTOR.
- [Aggregate data](https://github.com/Rahuljangs/querytessera/tree/main/results): machine-readable counts, paired comparisons and limitations.
- [Release notes](https://github.com/Rahuljangs/querytessera/blob/main/docs/release-notes.md): confidentiality, reproducibility, cost and licensing scope.
- [Contribution guide](https://github.com/Rahuljangs/querytessera/blob/main/CONTRIBUTING.md) and [data boundaries](https://github.com/Rahuljangs/querytessera/blob/main/SECURITY.md): how to extend the research without including restricted material.

The private documents, generated private questions, answers, traces and embeddings are withheld. The code is a newly written reference implementation; the historical proprietary harness is not distributed. The reference implementation and documentation are available under the [MIT license](https://github.com/Rahuljangs/querytessera/blob/main/LICENSE). Third-party dependencies retain their own licenses.

## Why “QueryTessera”?

A **tessera** is one piece of a mosaic. Each grounded query view reveals one useful facet of a document; its support links point back to the source that makes that facet meaningful.

The project is an evidence-backed application study, with clear conceptual predecessors. Its contribution is the measured comparison of document-level intent, chunk-level support and separate query scoring—not a claim of universal superiority or scientific priority.
