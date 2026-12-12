# What is in this release

This is the **v0.1.0 private research preview**, prepared on 2026-12-12. The [GitHub repository](https://github.com/Rahuljangs/querytessera) and [release downloads](https://github.com/Rahuljangs/querytessera/releases/tag/v0.1.0) require repository access.

## Included

- Newly written, provider-neutral numerical reference code.
- A small, entirely fictional example with hand-authored vectors.
- Aggregate experimental observations, denominators and limitations.
- A conceptual architecture, generic generation template and evaluation protocol.
- A release manifest and a conservative file-content check.

## Deliberately withheld

The private corpus is described only as **private sales presentation PDFs**. No private source documents, titles, quotes, questions, answers, conversation traces, embeddings, document identifiers, collection names, database dumps, internal URLs or credentials are included. The private assistant implementation and original experiment harnesses are also withheld. Source-to-result audit mappings remain outside this package.

The aggregate private findings are **author-reported results verified against locally retained experiment artifacts**. They cannot be independently reproduced from this repository because the underlying material is confidential. The public benchmark is named and linked, but the original benchmark runner and generated bank are not included either. Running the included demo does not reproduce any reported empirical score.

The reference implementation reproduces the documented numerical mechanisms and validates their behavior on constructed examples. It does not establish production scale, ANN performance, database integration, live assistant quality or new benchmark results.

## Validation of this package

A clean editable installation, the offline demo and **71 tests** passed on Python 3.12 during package preparation, including overflow rejection for channel scores and stable nDCG with extreme finite grades. The support-linked formulas were also compared with independent numerical calculations. Aggregate denominators and paired transitions were checked, the chart was visually inspected, and the archive was compared with its file manifest. [GitHub Actions](https://github.com/Rahuljangs/querytessera/actions) runs the tests, demo and package checks on Python 3.10 and 3.12 for each push; consult the run for the commit you download.

To regenerate the aggregate chart, install `.[plots]` and run `python scripts/plot_results.py`. Run `python scripts/package_release.py` to check the file set. To make a fresh archive outside the folder, use `python scripts/package_release.py --output ../querytessera-release.zip`; it refuses to overwrite an existing archive. Update the explicit approved-file list only after reviewing any new files.

## Publication details

No software license has been assigned in this package. Choose a license you are authorized to grant before presenting it as open-source software. No employer endorsement or ownership statement is implied. The name is a project name, not a claim of scientific priority.

The release checker catches known file classes and common sensitive patterns. It is an additional check, not proof that arbitrary future files are safe. New source material requires its own review. The accompanying ZIP contains only the files listed in its manifest; it contains no Git history or local environment.

## Cost scope

The packaged numerical demo and tests make no network requests or paid model calls. Historical public-benchmark costs are usage-derived estimates with a conservative embedding bound; they are not a billing invoice. Historical private experiments have no consolidated, verified cost total in this release.
