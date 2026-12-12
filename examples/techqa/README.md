# Public TechQA notebook

[Open in Colab](https://colab.research.google.com/github/Rahuljangs/querytessera/blob/main/examples/techqa/querytessera_public_demo.ipynb)
· [Read saved notebook outputs](https://github.com/Rahuljangs/querytessera/blob/main/examples/techqa/querytessera_public_demo.ipynb)
· [Frozen protocol](PROTOCOL.md)

This small case study uses public technical-support documents, existing TechQA
questions, and **real local BGE-small embeddings**. It preserves the first frozen
test scorecard, including lexical/hybrid comparisons, failures and uncertainty.
No API key is needed to replay it.

## What was measured

The corpus contains all 496 unique answerable-context documents from NVIDIA's
TechQA-RAG-Eval JSON, split into 2,939 chunks. Source-only agents authored 221
questions for 48 selected documents: 12 development and 36 test documents.
Twelve additional test documents remain untouched as regression witnesses.
This is selective augmentation, not a corpus-wide improvement estimate.

On the 36 augmented-target test questions, complete-reference-span Hit@5 is
25/36 for dense BGE and 27/36 for QueryTessera. BM25 and the conventional hybrid
also score 27/36; QueryTessera/BM25 scores 28/36. The primary paired increase is
5.6 percentage points with a 95% bootstrap interval of 0 to 13.9 points.
The rank-one span count moves from 15/36 to 19/36, with five gains and one loss.
Untouched witnesses stay at 11/12 top-five hits. Small samples, selective
coverage and incomplete relevance labels limit these observations.

Five final target answers cross chunk boundaries. Those cases remain in the
denominator. Exact reference-span containment is an auditable proxy, not a
complete semantic relevance assessment or downstream answer accuracy.

## Reproduce from the command line

From the repository root, using Python 3.12:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/techqa/requirements.txt
python examples/techqa/replay.py --output /tmp/querytessera-techqa-data.json
python examples/techqa/evaluate.py --phase test \
  --data /tmp/querytessera-techqa-data.json \
  --output /tmp/querytessera-techqa-results.json
python -m unittest discover -s examples/techqa -p test_evaluator.py -v
```

The notebook pins its helper files to a Git commit and validates their SHA-256
digests. Replay reconstructs original text from the publisher's pinned 4 MB
dataset; the repository stores coordinates, generated views and numeric vectors.
The freeze checks input files, evaluator code, dependency versions and installed
QueryTessera source hashes. Do not edit the freeze to make a changed run pass.
Create a separately named experiment for new data or settings.

The notebook was executed in a fresh Python 3.12 environment with an empty
artifact cache. All 10 code cells passed; saved rankings and metrics reproduced
exactly. The recorded execution took about 16 seconds after environment setup;
network, hardware and initial dependency installation affect your runtime.
GitHub CI independently runs the cached comparison on Linux. Colab is offered
as a convenient launch link; the recorded execution environment was local Python.

For fresh local embeddings, use the optional notebook cell or:

```sh
python -m pip install -r examples/techqa/requirements-regenerate.txt
python examples/techqa/embed.py \
  --data /tmp/querytessera-techqa-data.json \
  --output /tmp/querytessera-techqa-fresh-embeddings
```

The embedding model is pinned. Sources and questions use the appropriate
different instructions, with no silent truncation. CPU inference, model
downloads and a larger PyTorch installation are required. Array differences
across hardware kernels are possible; preserve the historical frozen vectors.

## Inspect the evidence

- `snapshot.json`: selected identities, chunk coordinates, question bank and
  supporting quotes. Full original texts are fetched from the public source.
- `freeze.json`, `dev_results.json`, `results.json`: settings, all three
  development weights, complete case metrics and top-ten rankings for seven arms.
- `generation-provenance.json`: source-only prompts, source hashes, all agent
  review findings and five corrections made before scoring. Exact generation
  model snapshot is unavailable; this is not a promise of identical regeneration.
- `embedding-provenance.json`: model revision, instructions, token handling,
  exact versions, measured encode times and cache integrity metadata.
- `case-audit.json`: post-run source review, including useful adjacent passages
  that strict span labels miss. This is agent review, not human adjudication.
- `independent-results-verification.json`: separate vector arithmetic and metric
  calculation matching all 120 dense/support-linked comparisons across 60 cases.
- `notebook-execution.json`: fresh-environment execution receipt.

Both main Hit@5 gains over dense retrieval were already found by BM25. The
rank-one loss moves the exact reference to second while retaining useful related
evidence first. The CVE-2017-10115 example remains an unresolved retrieval miss;
its supporting chunk received no question views under the per-document cap.
The previous negative SciFact observation is separate historical evidence and
is not rerun by this notebook.

## Cost and licenses

Additional external API spend: **$0**. Codex usage, hardware, electricity and
engineering time are excluded. Generation uses the saved source-only agent bank;
embedding and replay run locally. No confidential employer documents are used.

QueryTessera code is MIT. NVIDIA declares the dataset distribution Apache-2.0;
that license remains in force for derived source material. BGE-small is MIT.
See [ATTRIBUTION.txt](ATTRIBUTION.txt) and [APACHE-2.0.txt](APACHE-2.0.txt).
