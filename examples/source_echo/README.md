# Source Echo Audit

**Can a passage find its own source?** Source Echo Audit queries an index with
literal excerpts from its own chunks, then measures original-chunk recovery,
overlapping evidence, competing documents and regressions after vector averaging.
This is a practical name for a source-retrievability diagnostic, not a claim to
invent known-item retrieval or a substitute for independent question evaluation.

**[Open in Colab](https://colab.research.google.com/github/Rahuljangs/querytessera/blob/main/examples/source_echo/source_echo_audit.ipynb)
· [Read the executed notebook](https://github.com/Rahuljangs/querytessera/blob/main/examples/source_echo/source_echo_audit.ipynb)
· [Frozen protocol](PROTOCOL.md)**

The public study searches all **2,939 chunks from 496 TechQA documents**. It uses
real, locally encoded BGE-small embeddings: 8,817 short probes, 8,794 longer
probes, and 2,939 whole-chunk query-role controls. The primary endpoint is
same-document literal-content Hit@5 for the 64-token probe recipe. Short bodies
use all available tokens, and coincident windows are deduplicated. Three positions
per eligible chunk reveal whether different parts of a chunk remain retrievable.
These are embedding-model tokens, not words or semantic sections; windows can
include code, footers and incomplete words. The prepended title is excluded from
excerpt labels, even though it remains part of the indexed representation.

The candidate index and alpha 0.25 were frozen in the earlier TechQA study.
**These excerpts never generate or tune the candidate vectors.** All methods
search the same candidates: dense cosine, support-linked QueryTessera,
document-wide averaging and BM25. Literal overlap is intentional; a strong lexical
result is expected and does not establish natural-question performance.

## What the primary audit found

- Same-document content in the top five: dense **6,343/8,794**, support-linked
  QueryTessera **6,339/8,794**. There were **23 gains and 27 losses**; the
  document-cluster 95% interval for the difference includes zero.
- On the **421 probes from actually updated chunks**, hits rose **292 → 302**
  (18 gains, eight losses). That subgroup interval also includes zero.
- On **8,002 probes from unaugmented documents**, hits fell **5,830 → 5,816**
  (four gains, 18 losses). Their vectors stayed unchanged, but competitors moved.
- BM25 found **8,335/8,794** passages under the same primary label. Literal text
  recovery favors lexical matching.

The question study improved on its targeted question cohort; this separate
source audit exposes a different tradeoff. Do not describe it as an overall
source-recovery improvement. See [all results](results.json), the
[independent ranking checks](independent-audit-verification.json), and
[independently checked headline intervals](independent-uncertainty-verification.json).

## Read the labels separately

- **Strict parent:** the originally sampled chunk ID.
- **Same-document content:** an original chunk body in the source document containing the excerpt.
- **Any-document content:** an original chunk body anywhere containing the identical excerpt.
- **Owner document:** any chunk from the expected document, even without the excerpt.

Exact text in another document need not share the same authority or applicability.
Cosine is not a calibrated confidence score. Read paired gains/losses, margins and
document-macro rates alongside probe-micro averages. Unchanged vectors can still
lose rank when competitors move. The stored-vector identity control is an index
sanity check, not a semantic quality result.

## Replay without an API key

Run all cells in the notebook. Its default path recomputes every primary probe
against every candidate, checks the saved summary and displays gains and losses.
Set `RUN_ALL_PROBES = True` for all three probe recipes. Artifacts and helper code
are fetched at immutable Git commits and verified by SHA-256. The replay requires
internet access to fetch public artifacts and the pinned source dataset, but no
model-provider credentials. The notebook includes a separate regeneration recipe.

For a quick local integrity check from the repository root:

```bash
python -m pip install -r examples/techqa/requirements.txt
python -m unittest discover -s examples/source_echo -p 'test_*.py' -v
python examples/techqa/replay.py --output /tmp/techqa-data.json
python examples/source_echo/verify_replay.py --data /tmp/techqa-data.json
```

The last command checks a deterministic sample covering each probe recipe and
cohort against the recorded per-probe metrics. It is an integrity check rather
than a full benchmark rerun. Add `--all` to recompute all 20,550 probes and all
summary values. On Windows, replace the `/tmp` path with a writable local path.

To regenerate vectors and rankings, first install
`examples/techqa/requirements-regenerate.txt` and reconstruct the TechQA data.
Then, from `examples/source_echo`, use a new output folder:

```bash
python ../techqa/replay.py --output ../techqa/data.json
python audit.py --phase prepare --data ../techqa/data.json --embeddings ../techqa/embeddings.npz --upstream-freeze ../techqa/freeze.json --output regenerated
python audit.py --phase embed --data ../techqa/data.json --embeddings ../techqa/embeddings.npz --upstream-freeze ../techqa/freeze.json --output regenerated
python audit.py --phase evaluate --data ../techqa/data.json --embeddings ../techqa/embeddings.npz --upstream-freeze ../techqa/freeze.json --output regenerated
```

The freeze checks refuse changed inputs. Backend/library differences can change
newly encoded floats; replaying the cached vectors reproduces the recorded run.

## Public artifacts and boundaries

`public-artifact-manifest.json` records the exact reviewed replay files and hashes.
The compressed probe snapshot contains coordinates and labels; source text is
reconstructed from the existing public TechQA snapshot. Numeric embeddings are
float32 arrays loaded with `allow_pickle=False`. The per-probe archive preserves
all four methods' results, not only favorable examples.

Code is MIT licensed. Public source text is from NVIDIA's Apache-2.0 TechQA-RAG-Eval
distribution; retain the [attribution](../techqa/ATTRIBUTION.txt) and
[license](../techqa/APACHE-2.0.txt). No private collection text, queries, identifiers,
or embeddings are included. Additional paid external API spend was $0, excluding
agent usage, local compute, electricity and engineering time.

[Historical private aggregates](historical-aggregates.json) provide a separate
comparison on the earlier private sales-document excerpt audit. They preserve
their own model, denominators, alpha 0.5 and regression controls. Only aggregate
counts and precisely defined cosine populations are released; the underlying
private experiment cannot be independently reproduced from this repository.

This is one context corpus, not a million-document or approximate-index benchmark.
It diagnoses the combined corpus, chunker, encoder and ranking configuration;
it does not isolate database quality or prove answer accuracy. Pair it with the
[held-out TechQA question study](../techqa) and keep failures visible.
