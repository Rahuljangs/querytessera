# Source Echo Audit

This is a practical name for a **source retrievability diagnostic**, related to
known-item retrieval testing. It is not a claim to have invented retrievability,
and is not an estimate of how well unseen human questions will be answered.

## What it asks

If we copy a small passage from a document, can the index find the passage's
source again? If it cannot, does another chunk of the same document contain the
same words? Is there an exact duplicate in another document? How far ahead of,
or behind, the closest competing document is the source vector?

These questions help find overlap, duplicated content, ambiguous fragments,
poor representation, chunking effects, and ranking changes. They cannot alone
tell us whether the source is factually correct, fresh, complete, or useful to
a real user's question. Literal source overlap is deliberate in this diagnostic.

## Fixed public experiment

- Existing frozen TechQA case-study corpus: 496 documents, 2,939 chunks.
- Model: `BAAI/bge-small-en-v1.5`, revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384 dimensions, local CPU.
- Take exact source substrings defined by 24- and 64-model-token windows at
  beginning, middle, and end of every chunk body. Remove only the artificial
  title line added to each indexed chunk; retain original source text.
- If a body is shorter than a requested window, use the body. Deduplicate
  identical character spans within each chunk and requested length. Short
  bodies may still occur in both length groups; groups are reported separately.
- These are model-token windows, not hand-picked semantic sections or complete
  sentences. They can include stack traces, repeated footers, incomplete prose,
  and word fragments at WordPiece boundaries. That difficulty stays in the
  denominator rather than being filtered out after seeing retrieval scores.
- Query encoding uses the same query instruction as the preceding TechQA human
  question study. Stored source vectors have no query instruction. No text is
  silently truncated.
- Compare original dense vectors, support-linked QueryTessera vectors,
  document-wide question-centroid blending, and BM25. BM25 is a deliberately
  strong lexical comparator for copied text.
- Both averaging arms reuse the frozen question bank and `alpha=0.25` selected
  in the earlier human-question development set. No excerpt, excerpt label,
  or excerpt result is used to generate question views or tune the index.
- All 2,939 source chunks compete in exact flat retrieval. This isolates the
  representation and ranking; it does **not** test ANN approximations or large
  database query speed.

## Labels that should not be mixed

1. **Strict parent:** the exact chunk the excerpt was sampled from.
2. **Same-document content:** any original chunk body of that document containing
   the exact excerpt. This accepts valid neighboring chunks in overlap regions.
3. **Any-document content:** any original chunk body anywhere containing the
   exact excerpt. This accepts literal duplicates while exposing ambiguous source ownership.
4. **Owner document:** any chunk from the source document, even if that chunk
   does not contain the excerpt. This is the loosest label and may not provide
   the requested evidence.

Hit@1, Hit@5, and selected reciprocal-rank metrics are reported separately.
The primary endpoint is **64-token same-document-content Hit@5**. Cross-document
duplicates remain in the denominator and have explicit counts.
For excerpt labels, a match only in the artificial title prepended by the chunker
does not count as original-body containment; owner-document retrieval is reported
separately. The whole-chunk control instead matches complete indexed text.

## Geometry and untouched evidence

For cosine arms, report the parent-chunk cosine, strongest other-document
cosine, their difference, and the margin of the best same-document chunk that
actually contains the excerpt. A higher source cosine by itself does not prove
better separation. Cosine levels are not calibrated probabilities.

Report all sources together and separately for actually updated chunks,
unchanged chunks inside an augmented document, and unaugmented documents.
Also report position and requested length. An untouched vector can still lose
rank because a competitor moved. Summaries include probe-micro and
document-macro rates, paired wins/losses, and a fixed-seed 2,000-draw
document-cluster bootstrap interval. Probes from one document are not treated
as independent samples for the uncertainty estimate.

The machine-readable paired counters use `wins` for positive numeric deltas and
`losses` for negative deltas. For Hit/MRR/margin fields that matches the favorable
direction. For raw cosine fields, read those counters as **increases/decreases**:
a stronger competing-document cosine is not an improvement.

## Separate controls

**Full-chunk query-role re-encoding:** embed the whole indexed text again with
the query prefix and search all chunks. This is an easy identity-like test,
reported separately from excerpt probes.

**Stored-vector identity control:** reuse each original vector as its query.
This checks indexing/ranking consistency and should produce a self cosine near
one; it is mathematically circular and cannot establish semantic quality.
Exact duplicate vectors can make strict ID rank depend on the documented tie
breaker. Report a top-tie tolerance alongside strict rank.

## Reproduce

Use the existing `examples/techqa/requirements-regenerate.txt` environment.
From this directory, point each phase to the frozen `data.json`,
`embeddings.npz`, and `freeze.json` if they are not in `../run/`:

```bash
python audit.py --phase prepare
python audit.py --phase embed
python audit.py --phase evaluate
python -m unittest -v test_audit.py
```

`protocol-lock.json` fingerprints code, source inputs, settings and probes
before embedding/scoring. `embedding-provenance.json` records real embedding
versions, dimensions, token limit and elapsed time. Every probe, source offset,
equivalence label, rank and top-five result is retained. The experiment makes
no paid external API calls; local compute and existing agent usage are excluded
from the additional-API cost figure.
