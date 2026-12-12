# Public TechQA study: protocol fixed before scoring

This is a small, deliberately chosen technical-support case study. The goal is
to test task/symptom-to-document vocabulary mismatch, a plausible use case for
question-shaped indexing. It is not a random sample of every retrieval task.
No numerical improvement was required as a condition for retaining this run.

## Source and selection

- NVIDIA TechQA-RAG-Eval at revision
  `0b5bbc84b7f07d6d09d063130e90b716d8d4a32a`; published Apache-2.0.
- Real forum questions and their reference technical documents. QueryTessera
  question views are AI-authored; evaluation questions are existing TechQA
  questions, not rewritten or generated to match the bank.
- All 496 unique answerable-context documents are candidates. This is a
  reduced corpus, **not** the full 28,481-document TechQA collection.
- Only 48 documents receive generated views (12 development and 36 test).
  This deliberately measures **targeted augmentation of selected documents**.
  Its test cohort is not an unbiased estimate of improvement across all 496
  documents, nor a test of augmenting the entire corpus. The 12 untouched
  witnesses provide a small regression check, not corpus-wide assurance.
- Twelve development documents from original TRAIN; 36 augmented test
  documents plus 12 untouched witnesses from original DEV, with document IDs
  absent from TRAIN. The split is by document, not by product family; related
  products can occur in both groups. One question per selected document.
- Deterministic SHA-256 selection with seed
  `querytessera-public-20261213-v1`. Source/answer eligibility is fixed before
  retrieval: a nonempty exact answer substring and <=6,000-word document.
  Original TRAIN questions 000–038 were previewed during dataset discovery and
  excluded from selection. `prepare_sources.py` records all filtering counts.
- Existing DEV questions are held out from augmentation authors and tuning.
  Their indexed source documents are available to augmentation authors, as
  they would be during ordinary index construction. This is transductive
  indexing, not retrieval of unindexed documents.

## Chunking and embeddings

- Whitespace normalization only. BGE tokenizer: 340-token source windows,
  60-token overlap, <=80-token title prepended to every chunk for every arm.
- `BAAI/bge-small-en-v1.5`, revision
  `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, 384-dimensional real embeddings.
  CPU inference; no paid API. Source text has no instruction. User queries
  and generated views use the model's recommended retrieval query instruction.
- No silent truncation. Texts longer than 440 tokens are encoded in separate
  nonoverlapping pieces, followed by a token-weighted mean and normalization.
- All 2,939 chunks remain searchable in all arms. No relevant-document filter.

## Frozen augmentation instructions

Read only source chunks, never evaluation questions, reference answers or
retrieval rankings. For each substantive chunk, write up to two distinct,
plausible support questions: a symptom/goal question and a procedure/condition
question where supported. Include necessary product/version context. Avoid
copying titles or stuffing keywords. Do not ask for procedures when the source
only identifies a problem. Skip pure navigation, copyright, link-only and
uninformative list fragments. Cap each document at 12 questions and avoid
duplicates caused by overlapping chunks.

Every view must cite an existing chunk from its own document and include an
exact supporting quote. Authors perform a semantic self-review. Mechanical
quote/ownership checks are not proof that the entire question is entailed.
Generation uses Codex agents; the runtime does not expose a reproducible exact
model snapshot. Publish the actual bank, prompt, source hashes and review notes
so the experiment can be replayed without regenerating it.

## Comparisons and stopping rule

- Dense cosine, BM25 (lowercase Unicode `\w+`, k1=1.5, b=0.75), and their
  equal-weight reciprocal rank fusion (k=60).
- Support-linked centroid with alpha selected from {0.25, 0.5, 0.75} using
  development Support Hit@5 only; ties choose the smaller alpha.
- Document-wide centroid with the same selected alpha; support-linked
  question channel with fixed beta=1; BM25 + support-linked RRF with k=60.
- Primary endpoint: **Support Hit@5**. A labeled hit contains the complete
  whitespace-normalized reference-answer span. This is a reproducible span
  proxy, not a fresh semantic judgment of every possible answer-bearing chunk.
- Secondary: Hit@1, MRR@10, and same-document hit among the top five chunks.
  Retain cases whose answer crosses chunk boundaries as misses; show coverage.
  Partial evidence can still be useful, so these misses do not establish that
  retrieval is useless. Alternative unlabeled evidence may also be valid.
- Report paired wins/losses/ties, separate untouched witnesses, and a paired
  document-bootstrap 95% interval (2,000 draws, seed 20261213). Small samples
  and related products limit the precision and generality of that interval.
- Freeze bank, data, embeddings, code, dependencies and chosen alpha before
  scoring final questions. Do not tune the run after seeing final results.
- Keep the first final scorecard, including regressions and null results.
  Any later experiment must be labeled exploratory or use new held-out data.

## Scope and cost

No confidential employer documents enter this experiment. No paid external
embedding or generation API is used. Codex subscription/agent usage, hardware,
electricity and engineering time are outside that $0 external-API figure.
This study tests evidence retrieval, not answer accuracy, abstention, security
advice, current product support, or production readiness. Public benchmark
examples may have appeared in pretrained model data; contamination is unknown.
The earlier negative SciFact result remains separate historical evidence.
