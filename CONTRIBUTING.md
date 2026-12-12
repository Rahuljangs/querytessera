# Contributing to QueryTessera

Start with the [offline demo](examples/demo.py) and the [architecture](docs/architecture.md). This is a small numerical research toolkit. Generation providers, corpus ingestion, vector storage and assistant integrations are separate concerns.

## Develop locally

Follow the installation steps in the [README](README.md), then run:

```bash
python -m pytest -q
python examples/demo.py
python scripts/package_release.py
```

For a numerical change, add a constructed example that checks the mathematical behavior and its edge cases. Keep deterministic tie handling, explicit relevance labels and the flat cosine control. A meaningful result includes losses and untouched-document behavior as well as improvements.

## Protect source material

Use invented examples or data you are authorized to distribute. Never attach private documents, derived questions, model traces, embeddings or credentials to an issue, pull request, commit or release. Follow the [data boundaries](SECURITY.md).

For research claims, separate code correctness from retrieval quality and downstream answer quality. Follow the [evaluation protocol](docs/evaluation.md); label synthetic, AI-judged and author-reported observations clearly. Private aggregate results cannot be independently reproduced from this package.

## Prepare a release

Review every new file before adding its exact path to `APPROVED_FILES` in `scripts/package_release.py`. The checker rejects unexpected files and several sensitive patterns. Rebuild the manifest and ZIP after edits:

```bash
python scripts/package_release.py --output ../querytessera-reviewed.zip
python scripts/package_release.py
```

The output must be outside the repository and must not already exist. Keep local environments and raw experiment outputs outside the release. The archive manifest identifies every packaged file by its SHA-256 hash.

The reference implementation and documentation are MIT licensed. Contributions must be material you are authorized to share under that license; third-party dependencies retain their own licenses.
