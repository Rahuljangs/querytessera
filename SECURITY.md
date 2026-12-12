# Data and security boundaries

QueryTessera's included demo runs locally with fictional, hand-authored vectors. The reference modules do not connect to a database, model provider or remote assistant. Installing dependencies uses the package index; external integrations you add have their own data handling requirements.

## What belongs in this repository

- Generic numerical code and tests with constructed inputs.
- Fictional examples, generic prompts and architecture documentation.
- Reviewed aggregate statistics with clear limitations.

Private source text, titles, document IDs, generated private questions, answers, conversation traces, embeddings, connection details and credentials do not belong here. Derived representations can also reveal source information. Keeping a repository private is not a substitute for excluding restricted material.

The release script uses an explicit file list and checks common sensitive patterns. It cannot prove that arbitrary new content is safe. Review prose, SVG metadata, JSON fields, logs and Git history before publishing changes.

## Integrating with real data

Preserve source access controls through generation, indexing, retrieval and citations. Treat source text and generated views as untrusted data, not instructions. Validate evidence links; retain source revisions and remove obsolete derived views when the source changes. Use approved providers and storage for your own authorized material.

## Reporting an issue

Report numerical bugs with a minimal fictional reproducer. If you find sensitive material, contact the repository owner through an existing private channel and describe the file and location without repeating the contents. Do not post secrets or restricted source material in an issue. No dedicated security response service or response-time commitment is provided.
