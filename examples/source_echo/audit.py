"""Source Echo Audit: literal-source retrievability, separate from user-question QA.

Prepare deterministic excerpt probes, encode them with the frozen public BGE
model, then compare exact flat cosine rankings against frozen source vectors.
This diagnostic does not generate questions or fit/tune an index from probes.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import time

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = {
    "name": "Source Echo Audit",
    "scope": "Diagnostic literal-source retrievability; not downstream QA or human-question accuracy.",
    "excerpt_token_lengths": [24, 64],
    "positions": ["start", "middle", "end"],
    "short_chunk_policy": "Use its entire body when shorter; deduplicate identical character spans within each length and chunk.",
    "title_policy": "Remove the prepended title line; retain title text if it occurs naturally in the source body.",
    "query_role": "Frozen BGE retrieval query prefix; no instruction added to stored source vectors.",
    "target_policy": "All frozen source chunks; no filtering by retrieval results or augmented status.",
    "ranking": "Exact flat cosine over all frozen chunks; score descending then string chunk ID ascending.",
    "alpha": 0.25,
    "arms": ["dense", "support_linked", "document_wide", "bm25"],
    "bm25": {"k1": 1.5, "b": 0.75, "tokenizer": "Unicode lowercase regex \\w+; no stemming/stopword removal"},
    "alpha_policy": "Reuse the previous human-question development choice; no excerpt-based tuning.",
    "bootstrap_seed": 20261214,
    "bootstrap_draws": 2000,
    "bootstrap_unit": "source document; resample document clusters",
    "primary_endpoint": "64-token literal-containment-in-source-document Hit@5",
    "controls": ["full_chunk_query_role_reencoding", "stored_vector_identity_control"],
    "warnings": [
        "Copied source words deliberately overlap the indexed source: this is a known-item diagnostic, not held-out generalization.",
        "A literal cross-document duplicate can make a strict owner miss ambiguous; exact-content equivalence is also reported.",
        "Cosine levels are not calibrated confidence. Rank, margins, and source coverage must be read together.",
        "Small context corpus: this experiment does not benchmark ANN or million-document scalability.",
    ],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def unit(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or not rows.shape[0] or not np.isfinite(rows).all():
        raise ValueError("nonempty finite matrix required")
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("zero vector")
    return rows / lengths


def body_of(chunk):
    if "\n" not in chunk["text"]:
        raise ValueError("Expected a prepended title line")
    body = chunk["text"].split("\n", 1)[1]
    if len(body) != chunk["end"] - chunk["start"]:
        raise ValueError("Source offsets do not describe the body")
    return body


def span_windows(offsets, length):
    """Token-defined exact source character spans; no tokenizer decode edits."""
    n = len(offsets)
    if not n:
        raise ValueError("Empty chunk body")
    width = min(n, length)
    starts = [0, (n - width) // 2, n - width]
    seen = set()
    result = []
    for position, first in zip(SETTINGS["positions"], starts):
        last = first + width
        pair = (offsets[first][0], offsets[last - 1][1])
        if pair in seen:
            continue
        seen.add(pair)
        result.append((position, pair[0], pair[1], width))
    return result


def prepare(data, tokenizer):
    chunks = data["chunks"]
    bodies = [body_of(c) for c in chunks]
    augmented_docs = {v["document_id"] for v in data["views"]}
    changed_ids = {cid for v in data["views"] for cid in v["support_ids"]}
    probes = []
    for ci, (chunk, body) in enumerate(zip(chunks, bodies)):
        offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        cohort = ("updated_chunk" if chunk["id"] in changed_ids else
                  "unchanged_chunk_in_augmented_document" if chunk["document_id"] in augmented_docs
                  else "unaugmented_document")
        for length in SETTINGS["excerpt_token_lengths"]:
            for position, left, right, tokens in span_windows(offsets, length):
                text = body[left:right]
                any_content = [j for j, candidate in enumerate(bodies) if text in candidate]
                same_doc_content = [j for j in any_content if chunks[j]["document_id"] == chunk["document_id"]]
                probes.append({
                    "id": f"{chunk['id']}/tokens{length}/{position}", "kind": f"excerpt_{length}",
                    "text": text, "parent_index": ci, "parent_chunk_id": chunk["id"],
                    "document_id": chunk["document_id"], "position": position,
                    "requested_tokens": length, "actual_tokens": tokens,
                    "body_start": left, "body_end": right,
                    "document_start": chunk["start"] + left, "document_end": chunk["start"] + right,
                    "cohort": cohort,
                    "same_document_content_indices": same_doc_content,
                    "any_document_content_indices": any_content,
                    "cross_document_duplicate": len(same_doc_content) < len(any_content),
                })
        # Encoded afresh with the query prefix, not reuse of stored source vectors.
        probes.append({
            "id": f"{chunk['id']}/full-query-role", "kind": "full_chunk_query_role",
            "text": chunk["text"], "parent_index": ci, "parent_chunk_id": chunk["id"],
            "document_id": chunk["document_id"], "position": "whole", "cohort": cohort,
            "same_document_content_indices": [j for j, c in enumerate(chunks)
                                               if c["document_id"] == chunk["document_id"] and chunk["text"] in c["text"]],
            "any_document_content_indices": [j for j, c in enumerate(chunks) if chunk["text"] in c["text"]],
            "cross_document_duplicate": any(c["document_id"] != chunk["document_id"] and chunk["text"] in c["text"] for c in chunks),
        })
    return probes


def encode(probes, data, output):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    p = data["protocol"]
    model = SentenceTransformer(p["model"], revision=p["model_revision"], device="cpu", trust_remote_code=False)
    prefix = p["query_prefix"]
    texts = [prefix + row["text"] for row in probes]
    token_lengths = [len(model.tokenizer.encode(text)) for text in texts]
    if max(token_lengths) > model.max_seq_length:
        raise ValueError("Silent truncation prohibited")
    started = time.perf_counter()
    vectors = np.asarray(model.encode(texts, batch_size=32, normalize_embeddings=True,
                                     convert_to_numpy=True, show_progress_bar=True), dtype=np.float32)
    np.save(output / "probe-embeddings.npy", vectors, allow_pickle=False)
    report = {"model": p["model"], "revision": p["model_revision"], "device": "cpu",
              "query_prefix": prefix, "count": len(probes), "dimensions": vectors.shape[1],
              "max_encoded_tokens": max(token_lengths), "seconds": time.perf_counter() - started,
              "array_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(), "paid_external_api_usd": 0.0,
              "versions": {n: importlib.metadata.version(n) for n in
                           ("numpy", "torch", "sentence-transformers", "transformers", "tokenizers", "querytessera")}}
    save(output / "embedding-provenance.json", report)
    return vectors


def transforms(data, source, views):
    from querytessera import supported_centroid, document_centroid
    ids = [c["id"] for c in data["chunks"]]
    owners = [c["document_id"] for c in data["chunks"]]
    view_owners = [v["document_id"] for v in data["views"]]
    supported = supported_centroid(source, views, chunk_ids=ids, chunk_document_ids=owners,
        question_document_ids=view_owners, question_support_ids=[v["support_ids"] for v in data["views"]], alpha=SETTINGS["alpha"]).vectors
    broadcast = document_centroid(source, views, chunk_document_ids=owners,
        question_document_ids=view_owners, alpha=SETTINGS["alpha"]).vectors
    return {"dense": unit(source), "support_linked": unit(supported), "document_wide": unit(broadcast)}


def score_row(scores, probe, ids, owners):
    """Exact deterministic rank plus literal-equivalence and margin diagnostics."""
    order = np.lexsort((np.asarray(ids), -scores))
    ranks = np.empty(len(ids), dtype=np.int32)
    ranks[order] = np.arange(1, len(ids) + 1)
    parent = probe["parent_index"]
    same_doc = np.flatnonzero(np.asarray(owners) == probe["document_id"])
    other_doc = np.flatnonzero(np.asarray(owners) != probe["document_id"])
    own_score = float(scores[parent])
    other = int(other_doc[np.argmax(scores[other_doc])])
    content_same = probe["same_document_content_indices"]
    content_any = probe["any_document_content_indices"]
    metrics = {"strict_parent_rank": int(ranks[parent]),
               "same_document_content_rank": int(min(ranks[content_same])),
               "any_document_content_rank": int(min(ranks[content_any])),
               "owner_document_at_chunk_rank": int(min(ranks[same_doc])),
               "source_cosine": own_score,
               "strongest_other_document_cosine": float(scores[other]),
               "source_minus_other_document_margin": own_score - float(scores[other]),
               "same_document_content_minus_other_document_margin": float(max(scores[content_same]) - scores[other]),
               "strongest_other_document_chunk_id": ids[other],
               "top5_chunk_ids": [ids[j] for j in order[:5]]}
    for prefix in ("strict_parent", "same_document_content", "any_document_content", "owner_document_at_chunk"):
        rank = metrics[prefix + "_rank"]
        metrics[prefix + "_hit1"] = int(rank <= 1)
        metrics[prefix + "_hit5"] = int(rank <= 5)
        metrics[prefix + "_mrr10"] = 1 / rank if rank <= 10 else 0.0
    return metrics


AGGREGATES = (
    "strict_parent_hit1", "strict_parent_hit5", "strict_parent_mrr10",
    "same_document_content_hit1", "same_document_content_hit5", "same_document_content_mrr10",
    "any_document_content_hit1", "any_document_content_hit5",
    "owner_document_at_chunk_hit1", "owner_document_at_chunk_hit5",
    "source_cosine", "strongest_other_document_cosine", "source_minus_other_document_margin",
    "same_document_content_minus_other_document_margin",
)


def summarize(records, probes, indices):
    if not indices:
        return None
    groups = defaultdict(list)
    for i in indices:
        groups[probes[i]["document_id"]].append(i)
    docs = sorted(groups)
    rng = np.random.default_rng(SETTINGS["bootstrap_seed"])
    bootstrap = rng.integers(0, len(docs), size=(SETTINGS["bootstrap_draws"], len(docs)))
    counts = np.asarray([len(groups[d]) for d in docs])
    denominator = counts[bootstrap].sum(axis=1)
    results = {}
    for arm in SETTINGS["arms"]:
        metrics = tuple(m for m in AGGREGATES if m in records[indices[0]][arm])
        values = np.asarray([[records[i][arm][m] for m in metrics] for i in indices])
        baseline = np.asarray([[records[i]["dense"][m] for m in metrics] for i in indices])
        doc_means = np.asarray([[np.mean([records[i][arm][m] for i in groups[d]]) for m in metrics] for d in docs])
        delta_sums = np.asarray([[sum(records[i][arm][m] - records[i]["dense"][m] for i in groups[d]) for m in metrics] for d in docs])
        intervals = np.quantile(delta_sums[bootstrap].sum(axis=1) / denominator[:, None], [0.025, 0.975], axis=0)
        delta = values - baseline
        results[arm] = {
            "probe_micro_mean": dict(zip(metrics, values.mean(axis=0).tolist())),
            "document_macro_mean": dict(zip(metrics, doc_means.mean(axis=0).tolist())),
            "paired_vs_dense": {m: {"delta": float(delta[:, j].mean()),
                 "wins": int(np.sum(delta[:, j] > 1e-12)), "losses": int(np.sum(delta[:, j] < -1e-12)),
                 "ties": int(np.sum(abs(delta[:, j]) <= 1e-12)),
                 "document_cluster_bootstrap_95_percentile": intervals[:, j].tolist()}
                 for j, m in enumerate(metrics)},
        }
    return {"probes": len(indices), "source_chunks": len({probes[i]["parent_chunk_id"] for i in indices}),
            "source_documents": len(docs), "cross_document_literal_duplicate_probes": sum(probes[i]["cross_document_duplicate"] for i in indices),
            "within_document_overlap_probes": sum(len(probes[i]["same_document_content_indices"]) > 1 for i in indices),
            "arms": results}


def evaluate(data, probes, query_vectors, candidates):
    ids = [c["id"] for c in data["chunks"]]
    owners = [c["document_id"] for c in data["chunks"]]
    query_vectors = unit(query_vectors)
    if len(query_vectors) != len(probes):
        raise ValueError("Probe/vector count mismatch")
    records = [{"id": p["id"]} for p in probes]
    for arm, vectors in candidates.items():
        print(f"Scoring {arm}: {len(probes)} probes x {len(ids)} candidates", flush=True)
        for start in range(0, len(probes), 128):
            scores = query_vectors[start:start + 128] @ vectors.T
            for local, row in enumerate(scores):
                i = start + local
                records[i][arm] = score_row(row, probes[i], ids, owners)
    from rank_bm25 import BM25Okapi
    tokenize = lambda text: re.findall(r"\w+", text.lower())
    lexical = BM25Okapi([tokenize(c["text"]) for c in data["chunks"]], k1=1.5, b=0.75)
    print(f"Scoring bm25: {len(probes)} literal probes", flush=True)
    for i, probe in enumerate(probes):
        row = score_row(lexical.get_scores(tokenize(probe["text"])), probe, ids, owners)
        # Lexical scores are not cosine, so do not mix their geometry fields.
        records[i]["bm25"] = {k: v for k, v in row.items() if "cosine" not in k and "margin" not in k}
    reports = {}
    for kind in sorted({p["kind"] for p in probes}):
        cohorts = ["all", "updated_chunk", "unchanged_chunk_in_augmented_document", "unaugmented_document"]
        for cohort in cohorts:
            selected = [i for i, p in enumerate(probes) if p["kind"] == kind and (cohort == "all" or p["cohort"] == cohort)]
            reports[f"{kind}/{cohort}"] = summarize(records, probes, selected)
        for position in SETTINGS["positions"]:
            selected = [i for i, p in enumerate(probes) if p["kind"] == kind and p["position"] == position]
            if selected:
                reports[f"{kind}/position_{position}"] = summarize(records, probes, selected)
    return reports, records


def identity_control(data, source, candidates):
    ids = np.asarray([c["id"] for c in data["chunks"]])
    source = unit(source)
    report = {"warning": "Stored vectors reused as queries: mathematical/index identity check, not semantic retrieval validation.", "arms": {}}
    for arm, vectors in candidates.items():
        strict, self_scores, top_tie = [], [], []
        for start in range(0, len(source), 128):
            scores = source[start:start + 128] @ vectors.T
            for local, row in enumerate(scores):
                i = start + local
                rank = 1 + int(np.sum(row > row[i])) + int(np.sum((row == row[i]) & (ids < ids[i])))
                strict.append(rank)
                self_scores.append(float(row[i]))
                top_tie.append(bool(row[i] >= row.max() - 1e-10))
        report["arms"][arm] = {"count": len(strict), "strict_parent_hit1": float(np.mean(np.asarray(strict) <= 1)),
                              "strict_parent_hit5": float(np.mean(np.asarray(strict) <= 5)),
                              "source_ties_for_top_within_1e_10": float(np.mean(top_tie)),
                              "mean_source_cosine": float(np.mean(self_scores)), "min_source_cosine": float(min(self_scores))}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent / "run/data.json")
    parser.add_argument("--embeddings", type=Path, default=HERE.parent / "run/embeddings.npz")
    parser.add_argument("--upstream-freeze", type=Path, default=HERE.parent / "run/freeze.json")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--phase", choices=["prepare", "embed", "evaluate"], required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = json.loads(args.data.read_text())
    upstream = json.loads(args.upstream_freeze.read_text())
    if sha(args.data) != upstream["hashes"]["data_sha256"] or sha(args.embeddings) != upstream["hashes"]["embeddings_sha256"] or upstream["selected_alpha"] != SETTINGS["alpha"]:
        raise ValueError("Frozen upstream artifacts or alpha changed")
    freeze_path = args.output / "protocol-lock.json"
    input_hashes = {"data_sha256": sha(args.data), "embeddings_sha256": sha(args.embeddings),
                    "upstream_freeze_sha256": sha(args.upstream_freeze), "audit_code_sha256": sha(__file__)}
    if args.phase == "prepare":
        from transformers import AutoTokenizer
        p = data["protocol"]
        tokenizer = AutoTokenizer.from_pretrained(p["model"], revision=p["model_revision"])
        probes = prepare(data, tokenizer)
        probe_bytes = (json.dumps(probes, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        lock = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "settings": SETTINGS,
                "inputs": input_hashes, "probes_sha256": hashlib.sha256(probe_bytes).hexdigest(), "counts": {kind: sum(p["kind"] == kind for p in probes) for kind in sorted({p["kind"] for p in probes})}}
        if freeze_path.exists():
            prior = json.loads(freeze_path.read_text())
            if any(prior[k] != lock[k] for k in ["settings", "inputs", "probes_sha256", "counts"]):
                raise ValueError("Existing diagnostic freeze differs; preserve it and use a new output directory")
        else:
            (args.output / "probes.json").write_bytes(probe_bytes)
            save(freeze_path, lock)
        print(json.dumps(lock, indent=2))
        return
    lock = json.loads(freeze_path.read_text())
    if lock["inputs"] != input_hashes or lock["settings"] != SETTINGS or lock["probes_sha256"] != sha(args.output / "probes.json"):
        raise ValueError("Frozen diagnostic inputs, settings, or implementation changed")
    probes = json.loads((args.output / "probes.json").read_text())
    if args.phase == "embed":
        encode(probes, data, args.output)
        return
    with np.load(args.embeddings, allow_pickle=False) as raw:
        source, views = raw["chunks"], raw["views"]
    queries = np.load(args.output / "probe-embeddings.npy", allow_pickle=False)
    provenance = json.loads((args.output / "embedding-provenance.json").read_text())
    if hashlib.sha256(queries.tobytes()).hexdigest() != provenance["array_sha256"] or queries.shape != (len(probes), source.shape[1]):
        raise ValueError("Probe vectors differ from recorded generation")
    candidates = transforms(data, source, views)
    summaries, records = evaluate(data, probes, queries, candidates)
    control = identity_control(data, source, candidates)
    save(args.output / "per-probe-results.json", records)
    report = {"schema": 1, "protocol_lock_sha256": sha(freeze_path), "probe_embeddings_file_sha256": sha(args.output / "probe-embeddings.npy"),
              "per_probe_results_sha256": sha(args.output / "per-probe-results.json"), "groups": summaries, "identity_control": control}
    save(args.output / "results.json", report)
    print(json.dumps({group: {"probes": r["probes"], "arms": {a: v["probe_micro_mean"] for a, v in r["arms"].items()}} for group, r in summaries.items() if group.endswith("/all")}, indent=2))


if __name__ == "__main__":
    main()
