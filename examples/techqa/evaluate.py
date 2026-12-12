"""Frozen, exact retrieval comparison for the public TechQA case study.

Run ``python evaluate.py --phase dev`` once to select alpha on development
questions, then ``python evaluate.py --phase test`` to score the locked setup.
Neither phase calls an embedding provider. Test scoring refuses changed inputs,
code, dependencies or settings. The functions below are also notebook entrypoints.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import querytessera as querytessera_package
from rank_bm25 import BM25Okapi

from querytessera import (
    cosine_scores, document_centroid, evaluate_retrieval, question_channel_scores,
    supported_centroid, top_k,
)


HERE = Path(__file__).resolve().parent
ALPHAS = (0.25, 0.5, 0.75)
ARMS = ("dense", "bm25", "support_linked", "document_wide", "question_channel", "rrf", "rrf_support_linked")
METRICS = ("support_hit1", "support_hit5", "support_mrr10", "document_hit_at_chunk5")
SETTINGS = {
    "alpha_grid": list(ALPHAS),
    "selection_metric": "development support_hit5",
    "selection_tie_break": "smallest alpha",
    "question_channel_beta": 1.0,
    "rrf_k": 60,
    "rrf_inputs": ["dense", "bm25"],
    "rrf_support_linked_inputs": ["support_linked", "bm25"],
    "rrf_weights": [1.0, 1.0],
    "bm25_k1": 1.5,
    "bm25_b": 0.75,
    "bm25_tokenizer": "Unicode lowercase regex \\w+; no stemming or stopword removal",
    "ranking_tie_break": "string chunk ID ascending",
    "bootstrap_seed": 20261213,
    "bootstrap_draws": 2000,
    "bootstrap_unit": "query document_id; sample whole clusters with replacement",
    "primary_endpoint": "support_hit5",
    "denominator": "all queries, including queries with empty support_ids",
}


@dataclass
class Inputs:
    """Input arrays remain aligned with their JSON record order."""
    data: dict[str, Any]
    chunk_vectors: np.ndarray
    view_vectors: np.ndarray
    query_vectors: np.ndarray
    hashes: dict[str, str]

    @property
    def chunk_ids(self) -> list[str]:
        return [row["id"] for row in self.data["chunks"]]

    @property
    def chunk_owners(self) -> list[str]:
        return [row["document_id"] for row in self.data["chunks"]]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dependencies() -> dict[str, str]:
    return {name: version(name) for name in ("querytessera", "numpy", "rank-bm25")}


def implementation_hashes() -> dict[str, str]:
    """Fingerprint installed retrieval sources, including same-version edits.

    Store only package-relative names so the lock remains portable between
    virtual environments and normal versus editable installs.
    """
    package_file = getattr(querytessera_package, "__file__", None)
    if package_file is None:
        raise ValueError("querytessera implementation source is unavailable")
    package_root = Path(package_file).resolve().parent
    sources = sorted(package_root.rglob("*.py"))
    if not sources:
        raise ValueError("querytessera implementation source is unavailable")
    return {f"querytessera/{path.relative_to(package_root).as_posix()}": sha256_file(path)
            for path in sources}


def _text(value: Any, field: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")


def load_inputs(data_path: Path | str = HERE / "data.json",
                embeddings_path: Path | str = HERE / "embeddings.npz") -> Inputs:
    """Load public artifacts, reject malformed labels and non-finite vectors."""
    data_path, embeddings_path = Path(data_path), Path(embeddings_path)
    data = json.loads(data_path.read_text(encoding="utf-8"))
    for field in ("chunks", "views", "queries"):
        if not isinstance(data.get(field), list) or not data[field]:
            raise ValueError(f"data.{field} must be a nonempty list")
    ids: dict[str, str] = {}
    for chunk in data["chunks"]:
        for field in ("id", "document_id", "text"):
            _text(chunk.get(field), f"chunk.{field}")
        if chunk["id"] in ids:
            raise ValueError("duplicate chunk ID")
        ids[chunk["id"]] = chunk["document_id"]
    seen_queries: set[str] = set()
    owners = set(ids.values())
    for kind in ("views", "queries"):
        for row in data[kind]:
            _text(row.get("text"), f"{kind}.text")
            _text(row.get("document_id"), f"{kind}.document_id")
            if row["document_id"] not in owners:
                raise ValueError(f"{kind} owner absent from source corpus")
            supports = row.get("support_ids")
            if not isinstance(supports, list) or any(not isinstance(x, str) for x in supports):
                raise ValueError(f"{kind}.support_ids must be a list of strings")
            if len(supports) != len(set(supports)) or any(x not in ids for x in supports):
                raise ValueError(f"{kind} has duplicate or unknown support IDs")
            if any(ids[x] != row["document_id"] for x in supports):
                raise ValueError(f"{kind} support must belong to its named document")
            if kind == "views" and not supports:
                raise ValueError("generated views require at least one support link")
            if kind == "queries":
                _text(row.get("id"), "query.id")
                if row["id"] in seen_queries:
                    raise ValueError("duplicate query ID")
                seen_queries.add(row["id"])
                if row.get("split") not in {"dev", "test", "witness"}:
                    raise ValueError("query.split must be dev, test, or witness")
    query_families = {
        split: {q["document_id"] for q in data["queries"] if q["split"] == split}
        for split in ("dev", "test", "witness")
    }
    for a, b in (("dev", "test"), ("dev", "witness"), ("test", "witness")):
        if query_families[a] & query_families[b]:
            raise ValueError(f"source documents overlap between {a} and {b}")
    if query_families["witness"] & {v["document_id"] for v in data["views"]}:
        raise ValueError("witness source documents must remain unaugmented")
    with np.load(embeddings_path, allow_pickle=False) as archive:
        arrays = {field: np.asarray(archive[field], dtype=np.float64)
                  for field in ("chunks", "views", "queries")}
    dimensions = arrays["chunks"].shape[1] if arrays["chunks"].ndim == 2 else None
    for field, matrix in arrays.items():
        if (matrix.ndim != 2 or matrix.shape != (len(data[field]), dimensions)
                or not dimensions or not np.isfinite(matrix).all()
                or np.any(np.max(np.abs(matrix), axis=1) == 0)):
            raise ValueError(f"invalid or misaligned {field} embeddings")
    hashes = {"data_sha256": sha256_file(data_path),
              "embeddings_sha256": sha256_file(embeddings_path),
              "evaluator_sha256": sha256_file(Path(__file__))}
    return Inputs(data, arrays["chunks"], arrays["views"], arrays["queries"], hashes)


def split_indices(inputs: Inputs, split: str) -> list[int]:
    return [i for i, query in enumerate(inputs.data["queries"]) if query["split"] == split]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def score_arms(inputs: Inputs, indices: list[int], alpha: float) -> dict[str, np.ndarray]:
    """Score only selected query rows; all source chunks compete in every arm."""
    if not indices:
        raise ValueError("at least one query is required for scoring")
    queries = inputs.query_vectors[indices]
    ids, owners = inputs.chunk_ids, inputs.chunk_owners
    view_owners = [v["document_id"] for v in inputs.data["views"]]
    links = [v["support_ids"] for v in inputs.data["views"]]
    dense = cosine_scores(queries, inputs.chunk_vectors)
    tokens = [tokenize(c["text"]) for c in inputs.data["chunks"]]
    if not any(tokens):
        raise ValueError("BM25 requires at least one corpus token")
    bm25 = BM25Okapi(tokens, k1=SETTINGS["bm25_k1"], b=SETTINGS["bm25_b"])
    lexical = np.asarray([bm25.get_scores(tokenize(inputs.data["queries"][i]["text"]))
                          for i in indices], dtype=float)
    supported = supported_centroid(
        inputs.chunk_vectors, inputs.view_vectors, chunk_ids=ids,
        chunk_document_ids=owners, question_document_ids=view_owners,
        question_support_ids=links, alpha=alpha,
    ).vectors
    broadcast = document_centroid(
        inputs.chunk_vectors, inputs.view_vectors, chunk_document_ids=owners,
        question_document_ids=view_owners, alpha=alpha,
    ).vectors
    channel = question_channel_scores(
        queries, inputs.chunk_vectors, inputs.view_vectors, chunk_ids=ids,
        chunk_document_ids=owners, question_document_ids=view_owners,
        question_support_ids=links, beta=SETTINGS["question_channel_beta"],
    )
    support_scores = cosine_scores(queries, supported)
    positions = {chunk_id: i for i, chunk_id in enumerate(ids)}

    def fuse(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        rrf = np.zeros_like(first)
        for scores in (first, second):
            for row, values in enumerate(scores):
                # Fuse complete rankings, not a truncated candidate pool.
                for rank, chunk_id in enumerate(top_k(values, ids, len(ids)), start=1):
                    rrf[row, positions[chunk_id]] += 1.0 / (SETTINGS["rrf_k"] + rank)
        return rrf

    return {"dense": dense, "bm25": lexical,
            "support_linked": support_scores,
            "document_wide": cosine_scores(queries, broadcast),
            "question_channel": channel, "rrf": fuse(dense, lexical),
            "rrf_support_linked": fuse(support_scores, lexical)}


def _cluster_comparison(treatment: dict[str, dict[str, float]],
                        baseline: dict[str, dict[str, float]],
                        queries: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired query-macro delta; bootstrap whole document clusters."""
    clusters = sorted({q["document_id"] for q in queries})
    group = {name: i for i, name in enumerate(clusters)}
    sums = np.zeros((len(clusters), len(METRICS)))
    counts = np.zeros(len(clusters))
    deltas = np.asarray([[treatment[q["id"]][m] - baseline[q["id"]][m]
                          for m in METRICS] for q in queries])
    for row, query in enumerate(queries):
        index = group[query["document_id"]]
        sums[index] += deltas[row]
        counts[index] += 1
    rng = np.random.default_rng(SETTINGS["bootstrap_seed"])
    samples = rng.integers(0, len(clusters), size=(SETTINGS["bootstrap_draws"], len(clusters)))
    boot = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)[:, None]
    intervals = np.quantile(boot, [0.025, 0.975], axis=0)
    result: dict[str, Any] = {"cluster_count": len(clusters), "bootstrap_draws": SETTINGS["bootstrap_draws"],
                              "seed": SETTINGS["bootstrap_seed"], "units": "fraction; multiply by 100 for percentage points"}
    for column, metric in enumerate(METRICS):
        values = deltas[:, column]
        wins, losses = int(np.sum(values > 1e-12)), int(np.sum(values < -1e-12))
        result[metric] = {"delta": float(values.mean()), "wins": wins, "losses": losses,
                          "ties": len(values) - wins - losses,
                          "cluster_bootstrap_95_percentile": intervals[:, column].tolist()}
    return result


def evaluate_split(inputs: Inputs, split: str, alpha: float) -> dict[str, Any]:
    """Return metrics, paired changes and auditable top-ten rankings for a split."""
    indices = split_indices(inputs, split)
    queries = [inputs.data["queries"][i] for i in indices]
    if not queries:
        return {"split": split, "query_count": 0, "status": "no questions in this split"}
    qrels = {q["id"]: {cid: 1.0 for cid in q["support_ids"]} for q in queries}
    owners = dict(zip(inputs.chunk_ids, inputs.chunk_owners))
    arm_results: dict[str, Any] = {}
    for name, matrix in score_arms(inputs, indices, alpha).items():
        rankings = {q["id"]: top_k(matrix[i], inputs.chunk_ids, 10) for i, q in enumerate(queries)}
        at1, at5, at10 = [evaluate_retrieval(rankings, qrels, k=k) for k in (1, 5, 10)]
        per_query = {
            q["id"]: {
                "support_hit1": at1["per_query"][q["id"]]["hit"],
                "support_hit5": at5["per_query"][q["id"]]["hit"],
                "support_mrr10": at10["per_query"][q["id"]]["mrr"],
                "document_hit_at_chunk5": float(any(owners[cid] == q["document_id"]
                                                       for cid in rankings[q["id"]][:5])),
            } for q in queries
        }
        arm_results[name] = {
            "mean": {m: float(np.mean([row[m] for row in per_query.values()])) for m in METRICS},
            "counts": {m: int(sum(row[m] for row in per_query.values()))
                       for m in ("support_hit1", "support_hit5", "document_hit_at_chunk5")},
            "per_query": per_query,
            "top10_chunk_ids": rankings,
        }
    for name in ARMS:
        arm_results[name]["paired_vs_dense"] = _cluster_comparison(
            arm_results[name]["per_query"], arm_results["dense"]["per_query"], queries)
    with_labels = sum(bool(q["support_ids"]) for q in queries)
    return {"split": split, "query_count": len(queries),
            "document_clusters": len({q["document_id"] for q in queries}),
            "coverage": {"queries_with_support_labels": with_labels,
                         "queries_without_support_labels": len(queries) - with_labels,
                         "support_hit_ceiling": with_labels / len(queries),
                         "empty_support_query_ids": [q["id"] for q in queries if not q["support_ids"]]},
            "arms": arm_results}


def verify_freeze(inputs: Inputs, freeze: dict[str, Any]) -> None:
    if freeze.get("schema_version") != 1:
        raise ValueError("unsupported or absent freeze schema")
    if freeze.get("hashes") != inputs.hashes:
        raise ValueError("frozen data, embeddings or evaluator hash changed; do not score held-out data")
    if freeze.get("settings") != SETTINGS:
        raise ValueError("frozen evaluation settings changed")
    if freeze.get("dependencies") != dependencies():
        raise ValueError("dependency versions differ from the freeze; install its exact versions")
    if freeze.get("implementation_sha256") != implementation_hashes():
        raise ValueError("querytessera implementation source changed from the freeze; do not score held-out data")
    if freeze.get("selected_alpha") not in ALPHAS:
        raise ValueError("frozen alpha is absent from the prespecified development grid")


def develop(inputs: Inputs, freeze_path: Path | str = HERE / "freeze.json") -> tuple[dict, dict]:
    """Select alpha ONLY on development Hit@5; create or verify an immutable lock."""
    if not split_indices(inputs, "dev"):
        raise ValueError("development questions are required for alpha selection")
    freeze_path = Path(freeze_path)
    existing = json.loads(freeze_path.read_text()) if freeze_path.exists() else None
    if existing is not None:
        verify_freeze(inputs, existing)
    candidates = {alpha: evaluate_split(inputs, "dev", alpha) for alpha in ALPHAS}
    chosen = max(ALPHAS, key=lambda a: (candidates[a]["arms"]["support_linked"]["mean"]["support_hit5"], -a))
    selection = {str(a): candidates[a]["arms"]["support_linked"]["mean"] for a in ALPHAS}
    if existing is not None:
        if existing["selected_alpha"] != chosen or existing.get("development_grid") != selection:
            raise ValueError("development selection no longer reproduces the frozen result")
        freeze = existing
    else:
        freeze = {"schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                  "hashes": inputs.hashes, "dependencies": dependencies(), "settings": SETTINGS,
                  "implementation_sha256": implementation_hashes(),
                  "selected_alpha": chosen, "development_grid": selection}
        with freeze_path.open("x", encoding="utf-8") as stream:
            json.dump(freeze, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return freeze, {"phase": "dev", "selected_alpha": chosen, "development_grid": selection,
                    "dev": candidates[chosen]}


def evaluate_frozen(inputs: Inputs, freeze: dict[str, Any]) -> dict[str, Any]:
    """The only entrypoint that scores test/witness questions; requires a valid lock."""
    verify_freeze(inputs, freeze)
    if not split_indices(inputs, "test"):
        raise ValueError("test questions are required")
    return {"schema_version": 1, "phase": "test", "hashes": inputs.hashes,
            "dependencies": dependencies(), "settings": SETTINGS,
            "implementation_sha256": implementation_hashes(),
            "selected_alpha": freeze["selected_alpha"],
            "interpretation": "Evidence retrieval on public TechQA questions, not downstream answer accuracy.",
            "splits": {split: evaluate_split(inputs, split, freeze["selected_alpha"])
                       for split in ("dev", "test", "witness")}}


def compact_report(report: dict[str, Any]) -> dict[str, Any]:
    """Small console report; full auditable rankings stay in the output JSON."""
    splits = report.get("splits", {"dev": report.get("dev", {})})
    return {"phase": report["phase"], "selected_alpha": report["selected_alpha"],
            "splits": {name: {"query_count": row.get("query_count", 0),
                               "coverage": row.get("coverage"),
                               "means": {arm: value["mean"] for arm, value in row.get("arms", {}).items()}}
                       for name, row in splits.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "test"), required=True)
    parser.add_argument("--data", type=Path, default=HERE / "data.json")
    parser.add_argument("--embeddings", type=Path, default=HERE / "embeddings.npz")
    parser.add_argument("--freeze", type=Path, default=HERE / "freeze.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = load_inputs(args.data, args.embeddings)
    if args.phase == "dev":
        _, report = develop(inputs, args.freeze)
    else:
        if not args.freeze.exists():
            parser.error("test scoring requires the development freeze; run --phase dev first")
        report = evaluate_frozen(inputs, json.loads(args.freeze.read_text(encoding="utf-8")))
    output = args.output or HERE / ("dev_results.json" if args.phase == "dev" else "results.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(compact_report(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
