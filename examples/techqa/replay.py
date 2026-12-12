"""Reconstruct public texts from the pinned upstream dataset, without PyTorch.

Only coordinates, generated question views and embeddings are stored in this
repository. The original Apache-2.0 dataset is fetched from its publisher.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.request

SOURCE_URL = "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/0b5bbc84b7f07d6d09d063130e90b716d8d4a32a/train.json"
SOURCE_SHA256 = "69d97231509482ed6bd5ec1c4bc0607acb82a88d11169eb8383592d0ca8b93c7"

def digest(content):
    return hashlib.sha256(content).hexdigest()

def reconstruct(snapshot_path: Path, output: Path, source_path: Path | None = None):
    snapshot = json.loads(snapshot_path.read_text())
    raw = source_path.read_bytes() if source_path else urllib.request.urlopen(SOURCE_URL, timeout=90).read()
    if digest(raw) != SOURCE_SHA256:
        raise ValueError("Upstream dataset hash mismatch; do not silently update the experiment")
    rows = json.loads(raw)
    originals = {row["id"]: row for row in rows}
    documents = {}
    for row in rows:
        for context in row["contexts"]:
            name, text = context["filename"], context["text"]
            if name in documents and documents[name] != text:
                raise ValueError("Conflicting source document versions")
            documents[name] = text
    documents = {name: re.sub(r"\s+", " ", text).strip() for name, text in documents.items()}
    chunks = []
    for c in snapshot["chunks"]:
        text = c["title"] + "\n" + documents[c["document_id"]][c["start"]:c["end"]]
        chunks.append({"id": c["id"], "document_id": c["document_id"], "text": text,
                       "start": c["start"], "end": c["end"]})
    queries = []
    for q in snapshot["queries"]:
        original = originals[q["id"]]
        queries.append({"id": q["id"], "text": original["question"], "answer": original["answer"],
                        "document_id": q["document_id"], "split": q["split"],
                        "support_ids": q["support_ids"], "answer_spans": q["answer_spans"]})
    data = {"chunks": chunks, "views": snapshot["views"], "queries": queries, "protocol": snapshot["protocol"]}
    encoded = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode()
    if digest(encoded) != snapshot["reconstructed_data_sha256"]:
        raise ValueError("Reconstructed experiment differs from the frozen input")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(encoded)
    return data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path(__file__).with_name("snapshot.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    data = reconstruct(args.snapshot, args.output, args.source)
    print(f"Verified {len(data['chunks'])} chunks and {len(data['queries'])} questions; source and experiment SHA-256 match.")
