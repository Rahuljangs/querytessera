"""Create deterministic chunks and source-only generation packets.

The public questions are materialized for embedding/scoring, never passed to
the question-bank authors. No learned retrieval score affects this preparation.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

def prepare(source: Path, output: Path):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    documents = json.loads((source / "context-documents.json").read_text())
    manifest = json.loads((source / "split-manifest.json").read_text())
    chunks, source_map = [], {}
    for doc in sorted(documents, key=lambda d: d["document_id"]):
        docid = doc["document_id"]
        body = normalize(doc["text"])
        title = doc["text"].splitlines()[0]
        toff = tokenizer(title, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        title = title[:toff[min(79, len(toff)-1)][1]] if toff else ""
        offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        source_map[docid] = body
        for part, left in enumerate(range(0, len(offsets), 280)):
            right = min(left + 340, len(offsets))
            start, end = offsets[left][0], offsets[right-1][1]
            text = title + "\n" + body[start:end]
            assert len(tokenizer.encode(text)) <= 512
            chunks.append({"id": f"{docid}:{part:04d}", "document_id": docid,
                           "text": text, "start": start, "end": end})
            if right == len(offsets):
                break
    queries = []
    coverage = {}
    for name, default_split in [("dev-queries.json", "dev"), ("SEALED-test-queries.json", None)]:
        for raw in json.loads((source / name).read_text()):
            docid = raw["document_id"]
            split = default_split or ("test" if docid in manifest["selected_test_augmented_document_ids"] else "witness")
            answer = normalize(raw["answer"])
            body = source_map[docid]
            starts = [m.start() for m in re.finditer(re.escape(answer), body)] if answer else []
            supports = [c["id"] for c in chunks if c["document_id"] == docid
                        and any(c["start"] <= s and c["end"] >= s+len(answer) for s in starts)]
            queries.append({"id": raw["id"], "text": raw["question"], "answer": raw["answer"],
                            "document_id": docid, "split": split, "support_ids": supports,
                            "answer_spans": [[s, s+len(answer)] for s in starts]})
            coverage.setdefault(split, {"total": 0, "full_span_in_a_chunk": 0})
            coverage[split]["total"] += 1
            coverage[split]["full_span_in_a_chunk"] += bool(supports)
    protocol = {"dataset": "NVIDIA TechQA-RAG-Eval", "dataset_revision": "0b5bbc84b7f07d6d09d063130e90b716d8d4a32a",
                "model": MODEL, "model_revision": REVISION, "query_prefix": QUERY_PREFIX,
                "chunk_tokens": 340, "chunk_stride": 280, "title_max_tokens": 80,
                "primary_metric": "Support Hit@5", "alpha_grid": [0.25, 0.5, 0.75],
                "question_channel_beta": 1.0, "coverage": coverage,
                "labels": "Complete normalized reference-answer span contained in an original source chunk; empty labels retained as misses. Not independent semantic entailment judgments.",
                "scope": "496 answerable-context documents, not the full TechQA corpus; original DEV documents disjoint from TRAIN, one selected question per document."}
    output.mkdir(parents=True, exist_ok=True)
    save(output / "data.json", {"chunks": chunks, "views": [], "queries": queries, "protocol": protocol})
    for packet, ids in [("dev", manifest["selected_dev_document_ids"]),
                        ("test-a", manifest["selected_test_augmented_document_ids"][:18]),
                        ("test-b", manifest["selected_test_augmented_document_ids"][18:])]:
        save(output / f"packet-{packet}.json", [c for c in chunks if c["document_id"] in ids])
    provenance = source / "source-provenance.json"
    if not provenance.exists():
        provenance = source / "dataset-manifest.json"
    save(output / "source-manifest.json", {"dataset": json.loads(provenance.read_text()),
                                            "split": manifest, "protocol": protocol})
    print(json.dumps({"documents": len(documents), "chunks": len(chunks), "coverage": coverage,
                      "source_only_packets": ["dev", "test-a", "test-b"]}, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.source, a.output)
