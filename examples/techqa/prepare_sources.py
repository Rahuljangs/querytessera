#!/usr/bin/env python3
"""Prepare the fixed public TechQA study without printing evaluation questions.

Only the Python standard library is required. The downloaded dataset is pinned
by both revision and SHA-256. Its Apache-2.0 terms are separate from this
repository's MIT-licensed code. See the generated ATTRIBUTION.txt.

Example:
    python prepare_sources.py --output /tmp/querytessera-techqa

SEALED-test-queries.json is a workflow boundary, not encrypted storage. Do not
inspect it while selecting prompts, chunking, augmentation, or hyperparameters.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import urllib.request


REVISION = "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a"
DATASET_URL = "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/"
SOURCE_URL = f"{DATASET_URL}resolve/{REVISION}/train.json"
SOURCE_SHA256 = "69d97231509482ed6bd5ec1c4bc0607acb82a88d11169eb8383592d0ca8b93c7"
SEED = "querytessera-public-20261213-v1"
MAX_DOCUMENT_WORDS = 6000


def stable_order(identifier: str) -> str:
    return hashlib.sha256(f"{SEED}|{identifier}".encode()).hexdigest()


def write_json(destination: Path, value: object) -> None:
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def eligible(row: dict) -> bool:
    text = row["contexts"][0]["text"]
    return (
        bool(row["answer"].strip())
        and row["answer"] in text
        and len(text.split()) <= MAX_DOCUMENT_WORDS
    )


def grouped(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["contexts"][0]["filename"]].append(row)
    return dict(groups)


def prepare(output: Path, source_file: Path | None = None) -> dict:
    """Write source-only documents, fixed query splits, and provenance."""
    output = output.resolve()
    repository = Path(__file__).resolve().parents[2]
    if output == repository or repository in output.parents:
        raise ValueError("Choose an output directory outside the source repository.")
    output.mkdir(parents=True, exist_ok=True)
    cached_source = source_file or output / "train.json"
    if cached_source.exists():
        payload = cached_source.read_bytes()
    elif source_file is not None:
        raise FileNotFoundError(source_file)
    else:
        request = urllib.request.Request(
            SOURCE_URL, headers={"User-Agent": "QueryTessera-public-study/1"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read(5_000_001)
        if len(payload) > 5_000_000:
            raise ValueError("Pinned dataset unexpectedly exceeds the download limit.")
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("Dataset SHA-256 does not match the pinned source.")
    rows = json.loads(payload)
    if len(rows) != 910:
        raise ValueError("Unexpected dataset row count.")
    answerable = [row for row in rows if not row["is_impossible"]]
    if len(answerable) != 610 or any(len(row["contexts"]) != 1 for row in answerable):
        raise ValueError("Unexpected answerable-row schema.")
    documents: dict[str, str] = {}
    for row in answerable:
        context = row["contexts"][0]
        doc_id, text = context["filename"], context["text"]
        if doc_id in documents and documents[doc_id] != text:
            raise ValueError("Conflicting document bodies for one document ID.")
        documents[doc_id] = text
    if len(documents) != 496:
        raise ValueError("Unexpected source-document count.")
    original_train_documents = {
        row["contexts"][0]["filename"]
        for row in answerable
        if row["id"].startswith("TRAIN_")
    }
    development = [
        row
        for row in answerable
        if row["id"].startswith("TRAIN_")
        and int(row["id"].split("Q")[1]) > 38
        and eligible(row)
    ]
    heldout = [
        row
        for row in answerable
        if row["id"].startswith("DEV_")
        and row["contexts"][0]["filename"] not in original_train_documents
        and eligible(row)
    ]
    development_groups = grouped(development)
    heldout_groups = grouped(heldout)
    if (len(development), len(development_groups), len(heldout), len(heldout_groups)) != (
        414, 360, 114, 107
    ):
        raise ValueError("Unexpected eligibility counts.")
    development_ids = sorted(development_groups, key=stable_order)[:12]
    heldout_ids = sorted(heldout_groups, key=stable_order)[:48]
    augmented_ids, witness_ids = heldout_ids[:36], heldout_ids[36:]

    def query_rows(ids: list[str], groups: dict[str, list[dict]], cohort: str) -> list[dict]:
        selected = []
        for doc_id in ids:
            row = min(groups[doc_id], key=lambda item: stable_order(item["id"]))
            selected.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "answer": row["answer"],
                    "document_id": doc_id,
                    "answer_start": documents[doc_id].find(row["answer"]),
                    "cohort": cohort,
                }
            )
        return selected

    (output / "train.json").write_bytes(payload)
    write_json(
        output / "context-documents.json",
        [{"document_id": doc_id, "text": text} for doc_id, text in sorted(documents.items())],
    )
    for name, ids in (
        ("dev", development_ids),
        ("test-augmented", augmented_ids),
        ("test-witness", witness_ids),
    ):
        write_json(
            output / f"{name}-source-documents.json",
            [{"document_id": doc_id, "text": documents[doc_id]} for doc_id in ids],
        )
    write_json(output / "dev-queries.json", query_rows(development_ids, development_groups, "dev"))
    write_json(
        output / "SEALED-test-queries.json",
        query_rows(augmented_ids, heldout_groups, "augmented")
        + query_rows(witness_ids, heldout_groups, "untouched_witness"),
    )
    manifest = {
        "protocol_version": SEED,
        "selection_rule": (
            "Sort document IDs by sha256(seed + | + document_id); one query per selected "
            "document, sorted by same hash rule on query ID. Original TRAIN cases 000..038 "
            "excluded. Test source documents absent from all original TRAIN answerable "
            "contexts. Source corpus retains all496 unique answerable-context documents. "
            "No retrieval scores used."
        ),
        "eligibility": {
            "nonempty_exact_answer_substring": True,
            "document_max_whitespace_words": MAX_DOCUMENT_WORDS,
        },
        "answerable_total": 610,
        "original_train_answerable": 450,
        "original_dev_answerable": 160,
        "eligible_train_queries_excluding_preview": len(development),
        "eligible_train_documents": len(development_groups),
        "eligible_document_disjoint_dev_queries": len(heldout),
        "eligible_document_disjoint_dev_documents": len(heldout_groups),
        "selected_dev_document_ids": development_ids,
        "selected_test_augmented_document_ids": augmented_ids,
        "selected_test_witness_document_ids": witness_ids,
        "selected_queries": {"dev": 12, "test_augmented": 36, "test_untouched_witness": 12},
        "files": {
            name: {
                "bytes": (output / name).stat().st_size,
                "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest(),
            }
            for name in (
                "dev-source-documents.json",
                "test-augmented-source-documents.json",
                "test-witness-source-documents.json",
                "dev-queries.json",
                "SEALED-test-queries.json",
            )
        },
        "caveats": [
            "The 496-document corpus was selected by availability of TechQA answerable labels; "
            "it is not the full28,481-document corpus.",
            "This is transductive indexing: held-out documents may receive source-only "
            "augmentation. Queries and answers must remain sealed until final prompts, bank, "
            "chunking and hyperparameters are frozen.",
            "Exact answer matching and length filters can bias the study toward simpler "
            "cases; report attrition.",
            "Witness cases measure displacement caused by augmenting other documents, "
            "not abstention/no-answer behavior.",
        ],
    }
    write_json(output / "split-manifest.json", manifest)
    write_json(
        output / "source-provenance.json",
        {
            "dataset": "nvidia/TechQA-RAG-Eval",
            "publisher": "NVIDIA Corporation",
            "revision": REVISION,
            "url": SOURCE_URL,
            "sha256": SOURCE_SHA256,
            "bytes": len(payload),
            "declared_license": "Apache-2.0",
            "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
            "dataset_card_url": f"{DATASET_URL}blob/{REVISION}/README.md",
            "original_dataset_url": "https://github.com/IBM/techqa",
            "original_paper_url": "https://aclanthology.org/2020.acl-main.117/",
            "modifications": "Document deduplication, fixed subsets, and derived answer offsets; document text unchanged.",
            "source_schema": {"document_id": "original context filename", "text": "unchanged source text"},
            "heldout_attrition": {
                "original_DEV_answerable": 160,
                "after_excluding_TRAIN_document_overlap": 116,
                "nonexact_answer_exclusions": 1,
                "over_6000_word_document_exclusions": 1,
                "eligible_queries": 114,
                "eligible_documents": 107,
                "sampled_queries_one_per_document": 48,
            },
        },
    )
    (output / "ATTRIBUTION.txt").write_text(
        "TechQA-RAG-Eval, NVIDIA Corporation (dataset card creation date: 2025-05-05).\n"
        f"Source: {DATASET_URL}\nPinned revision: {REVISION}\n"
        "The publisher declares Apache-2.0 and commercial/non-commercial use.\n"
        "License: https://www.apache.org/licenses/LICENSE-2.0\n"
        f"Publisher's declaration: {DATASET_URL}blob/{REVISION}/README.md\n"
        "Derived from TechQA: https://github.com/IBM/techqa\n"
        "Original paper: The TechQA Dataset (Castelli et al., ACL 2020),\n"
        "https://aclanthology.org/2020.acl-main.117/\n"
        "The source consists of IBM technical support documents and developer forum questions.\n"
        "Changes: deduplicated documents, deterministic subsets, derived answer offsets.\n"
        "Document text has not been rewritten. No endorsement by NVIDIA or IBM is implied.\n"
        "The dataset license is separate from QueryTessera's MIT code license.\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory outside the source repository")
    parser.add_argument("--source", type=Path, help="Optional local train.json; the same SHA-256 is required")
    args = parser.parse_args()
    manifest = prepare(args.output, args.source)
    print(
        json.dumps(
            {
                "documents": 496,
                "queries": manifest["selected_queries"],
                "source_sha256": SOURCE_SHA256,
                "heldout_questions_printed": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
