# QueryTessera architecture

**Represent what a source says and how someone might ask for it, while preserving the link back to evidence.**

Documents describe capabilities, conditions and examples. Users ask about decisions, comparisons and tasks. Their language can differ even when they refer to the same evidence. A source-generated query bank provides additional representations of those information needs.

QueryTessera studies two places to use that bank: inside a blended chunk vector, or beside the source vectors as a separate scoring channel. These are alternative experiments, not a claim that every stage below belongs in one optimal production pipeline.

![Architecture: source chunks and grounded query views feed a flat cosine control, blended vectors or a separate question channel. All routes return original evidence.](diagrams/architecture.svg)

The diagram is a committed SVG so it renders without a diagram plugin. Its editable [Graphviz source](diagrams/architecture.dot) is included. Generation, embedding and assistant integration are external; the highlighted numerical methods are implemented here.

## Data model

A **document** owns source chunks and generated query views. Each query view also has explicit **support links** to the chunk or chunks that justify it. These two relations are different:

- Document ownership answers “which source did this query come from?”
- Evidence links answer “which part of that source can answer it?”

Keep original text, revision, conditions and citation identity alongside the source vectors. Do not replace authoritative text with synthetic questions. Embedding derived questions does not make them authoritative evidence.

The numerical package accepts vectors, document IDs and support IDs. Parsing, generation, embedding, storage, access control and answering are external integration points. IDs in the included demo are fictional.

## 1. Flat cosine control

Let `u(v) = v / ||v||`, let `x_i` be chunk i's source embedding, and let `q` be the incoming query embedding. Flat retrieval uses:

```text
score_flat(q, i) = u(q) · u(x_i)
```

All comparisons must use compatible embedding dimensions and model/task settings. The reference code checks shape, finite values and nonzero norms; it cannot infer semantic encoder compatibility from an array.

## 2. Document query centroid

For document d, let `Q_d` contain its generated query vectors `z_j`:

```text
g_d       = u(mean(u(z_j) for j in Q_d))
x_i_new   = u((1 - alpha) * u(x_i) + alpha * g_d)
```

Every targeted child chunk receives the same document centroid. This is the simplest form of the original idea: interpret the whole document, generate plausible information needs, then carry that intent into its chunks. The reference API is `document_centroid`.

The private fresh-question experiment used `alpha = 0.5` and reached **351/400 support hits at six**, compared with **147/400** for flat cosine. That result is distinct from the stronger support-linked variant below.

## 3. Support-linked query centroid

Let `P_i` contain only generated queries explicitly supported by chunk i:

```text
g_i       = u(mean(u(z_j) for j in P_i))
x_i_new   = u((1 - alpha) * u(x_i) + alpha * g_i)
```

If `P_i` is empty, keep the original source vector. The reference API is `supported_centroid`.

This retains document-level understanding during generation while making the vector change specific to evidence. A pricing paragraph should not inherit every implementation question from the same slide deck. In the private experiment this `alpha = 0.5` variant changed **64 chunks**, while **all 9,599 original candidate chunks** remained searchable. It reached **361/400** support hits at six.

Blending changes direction, not just magnitude. With nonzero unit inputs and equal weights, the new vector lies between the source and query-centroid directions. Conflicting facets can cancel or pull the representation away from useful source details. A zero centroid or zero blended vector is invalid; the package raises an error instead of silently indexing it.

## 4. Separate question channel

A centroid compresses all its question views. A separate channel preserves them. For a chunk with support links, compute:

```text
positive(q, i) = max(u(q) · u(z_j) for j in P_i)
negative(q, d) = max(u(q) · u(z_j) for j owned by a different document)

score_channel(q, i) = score_flat(q, i)
                      + beta * (positive(q, i) - negative(q, document(i)))
```

Chunks without support links retain their base score. The contrastive margin asks whether a matching query view is more specific to this source than to a competing source. It is a combined score, **not one cosine similarity**, and need not be bounded by −1 and 1.

The measured private channel used `beta = 2`. It was the development-selected winner within that method family; a separate conservative selection favored `beta = 0.5`. The value 2 is not a universal recommendation.

The reference channel requires queries owned by at least two distinct documents so a competing document exists. The negative maximum is over the supplied question bank, not every document in the source corpus. Historical aggregate records name this channel coefficient `alpha`; this package calls it `beta` to distinguish score fusion from vector blending.

This arm reached **349/400** support hits at six and **293/400** first-place support hits, compared with **361/400** and **235/400** for support-linked averaging. On a separate 483-probe non-target witness set, it lost ten flat-baseline hits versus twenty for averaging. It improved that tradeoff; it did not eliminate regressions.

The package also permits a document-wide positive question channel when support links are omitted. That convenience variant is **not** the historical support-linked result.

## 5. Optional evidence selection

The research also tested a second-stage selector, called **method 2** in the results ledger: interpret question facets, grade candidate evidence and select a context that covers the answer. A guarded follow-up kept more applicability conditions attached to evidence.

These are documented experiments, not implemented assistant integrations in this release. Whole-chunk bundles can exceed a context budget; status, dates and exceptions can be lost by aggressive selection. The guarded follow-up did not establish a net answer improvement. See [results](results.md).

## Routing and deployment implications

A question bank can propose document candidates, followed by chunk ranking within those candidates. A hard filter also imposes a ceiling: if the right document is excluded, no downstream ranker can recover it. In our broader passage-probe test an incomplete-bank filter regressed. Prefer evaluating a soft boost or union with flat candidates before committing to exclusion.

The reference implementation uses exact in-memory NumPy operations for transparent experiments. It is not an optimized production ANN service. At scale, a separate channel requires its own candidate-generation and score-fusion design; verify approximation recall against this exact version.

Version the source and query bank together. Rebuild or retire generated views when their source revision changes. Keep a reversible original index and measure untouched-document behavior. A larger absolute source cosine does not guarantee a better rank because competing vectors can move even more.
