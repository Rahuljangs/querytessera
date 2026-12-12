# Results and boundaries

The private corpus is described here only as **private sales presentation PDFs**. Its contents and the original assistant harness are withheld. The figures below are author-reported aggregate observations checked against locally retained records; running this repository's fictional demo does not reproduce them.

## 1. Fresh-question retrieval: the clearest gain

Ten PDFs were sampled from nineteen PDFs in an earlier twenty-document evaluation sample, rather than from the full corpus. The augmentation bank contained forty source-generated queries per PDF, or 400 in total. It was built from saved extracted text, not a new read of the original PDF binaries. The documents contained 66 chunks, 64 with explicit support links. All 9,599 corpus chunks competed in retrieval.

After the averaging vectors were frozen, 400 fresh queries were generated from those same documents. None had an exact normalized string match with the augmentation bank. They were not used to fit the vectors, but shared facts and paraphrases remain possible: 41 had a nearest-bank-query cosine of at least 0.95. The later question-channel study reused this suite as a fixed comparison. This is a fresh-wording test within the augmented domain, not an unseen-document test.

| Method | Support Hit@1 | Support Hit@6 | Gains / losses at six vs flat |
| --- | ---: | ---: | ---: |
| Flat cosine | 44/400 | 147/400 | — |
| Document query averaging, alpha 0.5 | 165/400 | 351/400 | 205 / 1 |
| Support-linked averaging, alpha 0.5 | 235/400 | **361/400** | **215 / 1** |
| Support-linked question channel, beta 2 | **293/400** | 349/400 | 207 / 5 |

“Support” means a chunk cited by question generation. These are incomplete automated relevance labels, not answer judgments. Support-linked averaging gained **53.5 percentage points** at six; a ten-document cluster bootstrap gave a descriptive 95% interval of **43.0–63.25 points**. Ten clusters provide limited independent evidence.

**Interpretation:** document-level query views helped; linking them to precise evidence helped further. The separate channel led at rank one, but averaging led at rank six. Choose the metric that matches the application rather than declaring one method universally better.

## 2. Fixed passage probes and untouched-document regressions

The earlier diagnostic used 1,000 source-derived probes from twenty documents. A 600/400 development/held-out split was used for that tuning round, although all probes had appeared in earlier diagnostics. These are copied 12/40-token excerpts with exact-occurrence labels; they do not model ordinary user questions.

| Cohort | Flat cosine | Support-linked averaging | Question channel |
| --- | ---: | ---: | ---: |
| All 1,000 probes | 358 | 510 | 498 |
| 400 held-out probes | 88 | 152 | 153 |
| 200 held-out probes from augmented sources | 46 | 118 | 116 |
| 483 probes with evidence wholly outside augmented documents | **183** | 163 | 173 |

All entries are exact-evidence hits in the top six. On the 483 non-target witnesses, averaging lost **20** baseline hits and the channel lost **10**, with no gains in either arm. Unchanged vectors can still lose rank when competitors move. That is why a targeted-domain gain is insufficient for a global rollout.

A dense document route using up to three chunk exemplars to select twenty documents scored **85/400**, below flat's **88/400**, on the held-out probes. Global BM25 scored **381/400**, and document-BM25 routing followed by chunk BM25 scored **370/400**. The strong lexical result is expected on copied source text; it does not establish natural-question superiority.

An in-bank replay reached **387/400** for averaging and **400/400** for a self-matching query proxy. Those queries were also used to construct the bank, so this is a plumbing/replay diagnostic and is not a generalization claim.

## 3. Did local assistant answers improve?

The fixed local suite contained ninety cases: sixty primary answerable cases, ten unsupported controls and twenty source-directed repeats. The repeats are not independent new topics. The primary group comprised forty single questions, ten compound questions and ten conversation follow-ups.

In the later paired three-arm run:

| Arm | Known-support retrieval before answering | AI-judged strict answer success |
| --- | ---: | ---: |
| Flat cosine | 34/60 | 43/60 |
| Support-linked averaging | **58/60** | **58/60** |
| Separate question channel | 54/60 | 57/60 |

Strict success required correctness, completeness, grounding and supported citations under the judge rubric. Averaging had **15 wins / 0 losses** versus flat on these sixty cases. The channel had **14 wins / 0 losses** versus flat, and **0 wins / 1 loss** versus averaging. These count only primary answerable cases; pooling secondary cohorts gives different totals.

All three arms passed **8/10** unsupported controls. The twenty source-directed repeats scored **15/20**, **19/20** and **18/20**, respectively. A separate earlier two-arm run scored **42/60 → 58/60** strict success; it should not be merged with the later **43/60 → 58/60** run. In that earlier run, the grounding component alone stayed **58/60** in both arms.

These were local runs of the assistant graph with one continuation per arm and AI judgments. They establish a promising application-specific signal, not human-certified accuracy or a production outcome.

## 4. Existing evaluation questions: smaller gains

An existing suite had thirty-one cases, of which twenty-four had answer references and seven were routing-only. Only twelve of the twenty-four had fully mapped local reference documents; ten were partially mapped and two were absent. Mapping is not proof of sufficient evidence.

| Arm | Strict success on 24 reference cases | Wins / losses vs flat |
| --- | ---: | ---: |
| Flat cosine | 13/24 | — |
| Ordinary averaging | 14/24 | 2 / 1 |
| Ordinary question channel | 13/24 | 2 / 2 |
| Targeted averaging | **15/24** | 4 / 2 |
| Targeted question channel | 12/24 | 2 / 3 |

The targeted bank used reference-linked documents and is exploratory. These smaller gains and regressions constrain the stronger synthetic-domain headline.

## 5. Hard question routing: coverage is the ceiling

Selecting documents from the top 100 question-vector hits, then retrieving averaged chunks within them, improved a combined-bank 400-query result from **354 to 365** support hits. However, restricting to *all* bank documents also scored **365**. This does not isolate a benefit from query-specific routing.

On 1,000 broader extractive probes, the same incomplete-bank filter dropped support hits from **502 to 405**. At least one mapped source document survived for only **565/1,000** probes. On the existing assistant suite it tied targeted averaging at **15/24**, with **three wins and three regressions**. The filter did not deliver a robust overall improvement.

## 6. Evidence selection and condition guards

These later experiments used a different, aspect-based “fully supported answer” rubric. They must not be numerically spliced into the earlier strict-composite runs.

| Arm | Fully supported / 24 planned cases | Unresolved judgments |
| --- | ---: | ---: |
| Flat cosine | 10 | 1 |
| Averaging | 12 | 1 |
| Question reranking | 11 | 0 |
| Aspect evidence selection, “method 2” | **14** | 1 |
| Question reranking + evidence selection | 11 | 0 |
| Global reranking control | 10 | 2 |

Method 2 had four wins, zero losses and two unresolved pairs versus flat, and two wins, zero losses and two unresolved pairs versus averaging. The combination did not beat the individual evidence-selection arm.

A subsequent condition-preservation rerun scored **8/24 flat, 12/24 averaging, 12/24 current method 2 and 12/24 guarded method 2**. The guard had **one win, two losses and two unresolved pairs** versus current method 2. It did not establish an overall improvement. Correctness alone and “safe handling” produced higher counts, but those are different metrics from fully completing a supported answer. All unresolved outcomes remain in the planned denominator.

## 7. Public transfer test: BEIR SciFact

The [public SciFact collection](https://huggingface.co/datasets/BeIR/scifact) contained **5,183 abstracts, 300 test queries and 339 positive judgments**. Each abstract was one indexed chunk. These results test retrieval, not assistant answers or multi-chunk PDF hierarchy.

The retained protocols record `gemini-embedding-001` at 3,072 dimensions, `RETRIEVAL_DOCUMENT` for source text and `RETRIEVAL_QUERY` for query views. Generation used `gemini-3.5-flash-lite`; the method-2 scoring model was `gemini-4-neon` with LOW thinking and 32 candidates. Averaging used `alpha = 0.5`; the separate channel used `beta = 2`. These are historical model identifiers, not a promise of current provider availability. The [aggregate JSON](../results/scifact.json) includes the recorded long-source embedding policy and follow-up generation settings.

This is partial run metadata. The release does not include the exact historical generation prompts, full input construction, BM25 tokenizer/parameters, dependency versions, pinned dataset revision or complete scoring budgets. Those omissions and the withheld runner/bank prevent an exact benchmark rerun from this package alone. The included generic prompt is for future experiments, not a claim to be the historical prompt.

| Method | nDCG@10 | Hit@6 | Recall@100 |
| --- | ---: | ---: | ---: |
| BM25 | 0.6857 | 235/300 | 0.9209 |
| **Flat cosine** | **0.8973** | 287/300 | **0.9933** |
| Generic query averaging | 0.8578 | 287/300 | 0.9900 |
| Question channel | 0.8279 | 281/300 | 0.9900 |
| Method 2 | 0.8644 | 287/300 | **0.9933** |
| Document-style averaging follow-up | 0.8777 | **288/300** | 0.9900 |

The follow-up analyzed the style of **809 training queries**, then generated a document profile and three declarative query views per abstract. The bank was evaluated as generated, without completing source-quality approval. It reused the same test set after the first results were observed, so it is exploratory.

Style-aware averaging improved nDCG by **0.01984** over generic averaging (paired bootstrap 95% interval **0.00429 to 0.03583**), but remained **0.01965 below flat** (interval **−0.03536 to −0.00446**). Against flat it had **17 nDCG wins, 38 losses and 245 ties**. The one-query net Hit@6 gain does not overturn the ranking regression.

The original five-arm metrics were checked across **24,000 metric cells** against official evaluation tooling; the follow-up added **14,400** checks. This validates metric calculation, not the semantic quality of generated views.

The combined original and follow-up study cost was **$35.9223** in usage-priced generation plus an embedding bound of **$2.6223**. The conservative full-rate total was **$38.5480**, below the **$48** cap. This is a usage-derived estimate, not an invoice; taxes, currency fees and engineering costs are excluded. The package itself makes no paid calls. [Cost basis](https://aistudio.google.com/docs/pricing)

## What these experiments support

Support-linked query augmentation is worth further testing where the source language differs from user intent. A separate channel is a useful alternative when preserving distinct query views and reducing displacement matters. Source-specific questions and correct evidence links matter more than trying to make vectors merely “unique.”

The evidence does not support a universal best retriever. The next decisive test is an untouched, human-reviewed real-question set with source-family separation, full-corpus witnesses and paired downstream evaluation. All aggregate details are retained in [private retrieval](../results/private-retrieval.json), [private assistant](../results/private-agent.json) and [public benchmark](../results/scifact.json) ledgers.
