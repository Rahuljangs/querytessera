# Evaluation that separates a good demo from a retrieval improvement

A higher cosine score is not the goal. The goal is to move answer-bearing evidence above competing evidence, and then let an assistant use it correctly.

## Three separate scorecards

1. **Retrieval:** did the result contain a known supporting chunk? At what rank? Did an unrelated document displace it?
2. **Answer use:** did the assistant answer correctly, retain the source's qualifications, and cite evidence that supports the answer?
3. **Regression:** did helping the augmented documents hurt documents that were left untouched? What happened to latency and cost?

Do not combine these into one unexplained “accuracy” number. A document can be relevant while its retrieved chunk lacks the answer. An assistant can answer correctly from prior knowledge while retrieval fails.

## Build a fixed evaluation ladder

| Test | What it can establish | What it cannot establish |
| --- | --- | --- |
| Document title → document | Index discoverability and identity collisions | Answer quality |
| Source excerpt → original/duplicate chunk | Neighborhood geometry and evidence recovery | Natural user-question performance |
| Fresh source-grounded questions → supporting chunks | Retrieval under independently generated wording | Human traffic accuracy or unseen-document generalization |
| Existing evaluation questions → verified evidence | Performance on an established question distribution | Complete corpus coverage |
| Paired assistant runs → blinded answer judgments | Whether retrieval changes help the local agent | Production quality without a live validation |
| Public benchmark → official relevance labels | Transfer beyond the private use case | Every downstream RAG task |

The private tests used several of these layers. They are different experiments, not interchangeable replications. The public results are an important transfer check.

## Source Echo Audit: source recoverability

The [public Source Echo notebook](../examples/source_echo/source_echo_audit.ipynb)
implements the source-excerpt layer against all 2,939 public TechQA chunks. It
uses deterministic 24- and 64-token windows from the start, middle and end of
each chunk, plus whole-chunk controls. Its primary endpoint accepts a chunk in
the original document containing the entire selected excerpt. Strict chunk ID,
identical text anywhere, and source-document identity are reported separately.

Keep the index fixed before creating these probes. Do not average the probe
vectors into the candidate vectors and call their subsequent recovery a test.
This implementation reuses the existing question bank and alpha 0.25 without
excerpt-based tuning. All candidates remain in the competition, and BM25 is
included because literal source words favor lexical matching.

The diagnostic measures the combined corpus, chunking, encoder and retrieval
configuration. It can expose competition and ambiguous overlap; it cannot by
itself establish database quality, factual correctness or real-question accuracy.
Stored vectors queried against themselves form a mathematical identity control,
not an independent semantic test. Read the [frozen protocol](../examples/source_echo/PROTOCOL.md)
for coverage, deterministic ties, document-cluster intervals and limits.

## Freeze before scoring

- Snapshot the corpus, chunk boundaries, source revisions, embedding model and task settings.
- Split by document or document family when testing generalization. Closely related versions belong in the same split.
- Learn query style from training data or aggregate historical behavior. Keep evaluation questions out of generation prompts.
- Freeze the generated bank, evidence mapping, generation prompt, mixing weights and candidate policy.
- Generate or reserve evaluation questions separately. Save their source support before searching.
- Run every arm against the same corpus and question set with deterministic ties.
- Preserve missing-evidence and failed-response cases in the denominator. Report missing source coverage separately.
- Record all tested settings. A winner selected after looking at test results is exploratory.

For confidentiality, the private records behind this release remain private. This repository contains aggregate observations and a newly written reference implementation, not those original datasets or full experiment harnesses.

## Metric definitions

**Support Hit@k** is the fraction of questions whose first k results contain at least one known supporting chunk. This needs evidence labels; it is stricter than same-document membership. Alternative relevant chunks absent from the labels can still be missed by this metric.

**Document Hit@k** asks only whether any result belongs to the expected document. **Exact recovery** asks whether the original excerpt or a known duplicate was found. Neither alone proves that an answer is supported.

**Recall@k** is the fraction of all labeled relevant items recovered, averaged over queries. It differs from Hit@k when a query has multiple relevant items.

**MRR@k** rewards the first relevant result. **nDCG@k** rewards the ranking of relevant results, using the relevance labels available in that test. The reference package treats positive grades as relevant for Hit, Recall and MRR, and uses linear nonnegative gains for nDCG. The reported experiments use binary relevance labels; their public benchmark numbers were separately checked against the official evaluation tooling.

For every comparison report **paired wins, losses and ties**, not just net improvement. For correlated questions from a few PDFs, use document/family-level uncertainty analysis rather than treating every question as an independent draw.

## Answer evaluation

Use the same agent, prompts, model version, tool budget and context limits across arms. Cache source data, not answers. Capture retrieval outcomes, answers and citations independently. Mask method names from an automated judge and verify its failures. A fresh rerun can change the answer score even with an unchanged retriever.

These are recommendations for future evaluations. The published historical metadata does not establish all of these controls, including complete judge versions and blinding details; do not infer that a recommendation was a verified property of every reported run.

Keep these judgments distinct:

- Strict success under a particular rubric.
- Fully source-supported answer.
- Correct applicability, status, dates and licensing conditions.
- Appropriate refusal or clarification when evidence is absent.
- Citation correctness.

Automated judgments are provisional labels. A human audit and an untouched real-question set are the next validation steps.

## A practical acceptance rule

Choose weights on development data. On a frozen test set, require a paired evidence improvement, an acceptable non-target regression budget and no deterioration in conditions/citations. Verify the downstream assistant separately. If the baseline already performs strongly, preserve it unless the changed method proves a useful tradeoff.

The test in this release on scientific abstracts is a concrete example: style-aware averaging improved on generic averaging but did not beat flat cosine on nDCG@10.
