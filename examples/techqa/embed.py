"""Regenerate real embeddings locally; no API key or paid service is used."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
import numpy as np

def sha(data):
    return hashlib.sha256(data).hexdigest()

def encode_all(data, output: Path):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    p = data["protocol"]
    generator_versions = {n: importlib.metadata.version(n) for n in ("numpy", "torch", "sentence-transformers", "transformers", "tokenizers")}
    started = time.perf_counter()
    model = SentenceTransformer(p["model"], revision=p["model_revision"], device="cpu", trust_remote_code=False)
    load_seconds = time.perf_counter() - started
    output.mkdir(parents=True, exist_ok=True)
    arrays, records = {}, {}
    for kind in ("chunks", "views", "queries"):
        texts = [x["text"] for x in data[kind]]
        prefix = "" if kind == "chunks" else p["query_prefix"]
        identity = sha(json.dumps([texts, p["model"], p["model_revision"], prefix, "nonoverlap-440-token-unit-token-weighted-mean-v1", generator_versions], sort_keys=True).encode())
        cache = output / f"{kind}-{identity}.npy"
        record = output / f"{kind}-{identity}.json"
        if cache.exists() and record.exists():
            arrays[kind] = np.load(cache, allow_pickle=False)
            records[kind] = json.loads(record.read_text())
            a, r = arrays[kind], records[kind]
            if (a.shape != (len(texts), 384) or a.dtype != np.float32 or not np.isfinite(a).all()
                    or r.get("array_sha256") != sha(a.tobytes())
                    or r.get("input_identity_sha256") != identity
                    or r.get("generator_versions") != generator_versions):
                raise ValueError(f"Corrupt or incompatible {kind} embedding cache; preserve it and use a fresh output directory")
            print(f"{kind}: reused {len(texts)} cached real vectors", flush=True)
            continue
        flat, groups = [], []
        for text in texts:
            offsets = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            parts = []
            for i in range(0, len(offsets), 440):
                end = min(i + 440, len(offsets))
                piece = prefix + text[offsets[i][0]:offsets[end-1][1]]
                assert len(model.tokenizer.encode(piece)) <= model.max_seq_length
                parts.append((len(flat), end - i))
                flat.append(piece)
            if not parts:
                raise ValueError("Cannot embed empty text")
            groups.append(parts)
        clock = time.perf_counter()
        raw = model.encode(flat, batch_size=32, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=True) if flat else np.empty((0, 384))
        vectors = []
        for parts in groups:
            vector = np.average(raw[[i for i, _ in parts]], axis=0, weights=[w for _, w in parts])
            vectors.append(vector / np.linalg.norm(vector))
        array = np.asarray(vectors, dtype=np.float32).reshape(len(texts), 384)
        assert np.isfinite(array).all()
        arrays[kind] = array
        records[kind] = {"count": len(texts), "encoded_segments": len(flat),
                         "generator_versions": generator_versions,
                         "input_identity_sha256": identity, "array_sha256": sha(array.tobytes()),
                         "encoding_seconds": time.perf_counter()-clock,
                         "max_segments_per_text": max(map(len, groups), default=0)}
        np.save(cache, array, allow_pickle=False)
        record.write_text(json.dumps(records[kind], indent=2)+"\n")
    np.savez_compressed(output / "embeddings.npz", **arrays)
    report = {"model": p["model"], "revision": p["model_revision"], "device": "cpu", "dimensions": 384,
              "source_instruction": "none", "question_instruction": p["query_prefix"],
              "long_text_policy": "No silent truncation: nonoverlapping <=440 token pieces; normalized piece embeddings, token-weighted mean, unit normalization.",
              "source_chunking": "340 tokens with 60 overlap and <=80-token title; under 440 tokens before encoding",
              "model_load_seconds_this_invocation": load_seconds, "paid_external_api_usd": 0.0,
              "cost_exclusions": ["Codex subscription or agent usage", "local electricity", "engineering time"],
              "versions": {n: importlib.metadata.version(n) for n in ("querytessera", "numpy", "torch", "sentence-transformers", "transformers")},
              "arrays": records}
    (output / "embedding-provenance.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: {"vectors": len(v), "shape": list(v.shape)} for k,v in arrays.items()}), flush=True)
    return report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    encode_all(json.loads(a.data.read_text()), a.output)
