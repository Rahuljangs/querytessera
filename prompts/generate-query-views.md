# Source-grounded query views

This is a new, generic template for future experiments. It is not the exact prompt used by every historical run in the results ledger.

## Inputs

- One document, divided into stable chunk IDs, with its title and source revision.
- A generic description of the target users and their tasks.
- An aggregate query-style profile learned only from training/development data.
- A requested number of diverse views, chosen on development data.

## Instruction template

Read the document as a whole. Identify what it can actually support. Produce a concise document profile and query views that a member of the target audience could use to find that evidence.

For every query view:

1. Express one useful information need in the target audience's style. A query may be a question, a short phrase, or a declarative claim if that is the real task.
2. Ground it in explicit source evidence. Return the supporting chunk IDs and short exact source spans for private validation.
3. Preserve material qualifiers: status, time, jurisdiction, eligibility, product/version, licensing, population, measurement and exceptions. Do not turn a proposed capability into an available capability.
4. Do not invent unsupported benefits, comparisons, numbers or conditions.
5. Cover distinct source facets instead of producing superficial paraphrases. If the source does not support enough distinct views, return fewer and say why.
6. Never use evaluation questions or answer keys as input. Do not claim that these are actual user questions.

Return structured fields:

```json
{
  "document_profile": {
    "purpose": "...",
    "audience_tasks": ["..."],
    "material_conditions": ["..."]
  },
  "query_views": [
    {
      "text": "...",
      "intent": "...",
      "support_chunk_ids": ["..."],
      "exact_support_spans": ["..."],
      "conditions": ["..."]
    }
  ]
}
```

## Validation before embedding

Validate IDs, ownership and exact spans mechanically, then assess semantic support on a sample or every view when affordable. Check whether the stated condition actually limits the claim. Exact-span matching alone does not prove that the question is answerable. Reject or revise unsupported views before freezing the bank, and record the revisions.

Keep private spans, profiles and query views out of a public repository. Store original source text separately from generated retrieval representations. Only original evidence should be used as authority for the assistant's answer.
