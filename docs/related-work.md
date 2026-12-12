# Context and related work

QueryTessera is a name for this research package and its document-owned query-view experiments. It is not a claim to have invented synthetic-query augmentation, vector blending, or multi-vector retrieval. The useful contribution here is the explicit comparison of representations, scope, regressions and downstream answer behavior in one application study.

- **[Document Expansion by Query Prediction / Doc2Query](https://arxiv.org/abs/1904.08375)**, Nogueira et al., 2019. Generates likely queries from documents and uses them for document expansion. QueryTessera explores dense-vector blending and a separate scoring channel; the document-to-query idea has clear prior art.
- **[HyDE](https://aclanthology.org/2023.acl-long.99/)**, Gao et al., 2023. Generates a hypothetical document from a query and embeds it for retrieval. Its generation happens on the query side, whereas this package studies source-generated query views prepared during indexing.
- **[ColBERT](https://arxiv.org/abs/2004.12832)**, Khattab and Zaharia, 2020. Uses token-level representations and late interaction. It motivates preserving multiple matching views, but a document-owned question channel is not ColBERT's token-scoring architecture.
- **[RAPTOR](https://arxiv.org/abs/2401.18059)**, Sarthi et al., 2024. Builds a recursive tree of clustered, summarized representations. It is relevant to hierarchical retrieval, not an implementation included here.
- **[BEIR](https://github.com/beir-cellar/beir)** and its **[SciFact dataset](https://huggingface.co/datasets/BeIR/scifact)** provide the public retrieval transfer test reported in this repository.

The name is intended to be distinctive: a tessera is a piece of a mosaic, as each query view reveals one facet of a source. An exact-name web and GitHub repository search found no obvious existing match when this package was prepared on 2026-12-12. This is a naming check, not a trademark clearance.
