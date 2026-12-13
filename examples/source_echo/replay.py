"""Small portable helpers for replaying the Source Echo Audit from cached vectors."""
from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reconstruct_probes(snapshot_path, data, output=None):
    raw = Path(snapshot_path).read_bytes()
    snapshot = json.loads(gzip.decompress(raw) if str(snapshot_path).endswith(".gz") else raw)
    probes = []
    for template in snapshot["probes"]:
        probe = dict(template)
        chunk = data["chunks"][probe["parent_index"]]
        if chunk["id"] != probe["parent_chunk_id"] or chunk["document_id"] != probe["document_id"]:
            raise ValueError("Probe source identity mismatch")
        if probe["kind"] == "full_chunk_query_role":
            text = chunk["text"]
        else:
            body = chunk["text"].split("\n", 1)[1]
            text = body[probe["body_start"]:probe["body_end"]]
            if len(text) != probe["body_end"] - probe["body_start"]:
                raise ValueError("Probe source offsets mismatch")
        # Restore the original JSON field order for the protocol fingerprint.
        probe = {key: text if key == "text" else probe[key] for key in snapshot["key_order_by_kind"][probe["kind"]]}
        probes.append(probe)
    encoded = (json.dumps(probes, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != snapshot["reconstructed_probes_sha256"]:
        raise ValueError("Reconstructed probes differ from the frozen inputs")
    if output is not None:
        Path(output).write_bytes(encoded)
    return probes


def verify_inputs(folder, data_path, source_embeddings_path, upstream_freeze_path, probes):
    import querytessera
    folder = Path(folder)
    lock = json.loads((folder / "protocol-lock.json").read_text())
    for key, path in [("data_sha256", data_path), ("embeddings_sha256", source_embeddings_path),
                      ("upstream_freeze_sha256", upstream_freeze_path), ("audit_code_sha256", folder / "audit.py")]:
        if sha256(path) != lock["inputs"][key]:
            raise ValueError(f"Frozen input changed: {key}")
    upstream = json.loads(Path(upstream_freeze_path).read_text())
    installed = {name: importlib.metadata.version(name) for name in upstream["dependencies"]}
    if installed != upstream["dependencies"]:
        raise ValueError("Retrieval dependency versions differ from the frozen experiment")
    package_root = Path(querytessera.__file__).resolve().parent
    implementation = {f"querytessera/{path.relative_to(package_root).as_posix()}": sha256(path)
                      for path in sorted(package_root.rglob("*.py"))}
    if implementation != upstream["implementation_sha256"]:
        raise ValueError("Installed QueryTessera implementation differs from the frozen experiment")
    probe_bytes = (json.dumps(probes, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    if hashlib.sha256(probe_bytes).hexdigest() != lock["probes_sha256"]:
        raise ValueError("Frozen probes changed")
    with np.load(folder / "probe-embeddings.npz", allow_pickle=False) as archive:
        vectors = archive["probes"]
    provenance = json.loads((folder / "embedding-provenance.json").read_text())
    if (vectors.dtype != np.float32 or vectors.shape != (len(probes), 384)
            or not np.isfinite(vectors).all()
            or hashlib.sha256(vectors.tobytes()).hexdigest() != provenance["array_sha256"]):
        raise ValueError("Frozen query embeddings changed")
    return vectors, lock


def compare_summaries(actual, expected, tolerance=1e-12):
    """Verify counts, all means, paired deltas/intervals, and wins/losses/ties."""
    checked = 0
    def visit(left, right, path=""):
        nonlocal checked
        if isinstance(left, dict):
            if set(left) != set(right):
                raise AssertionError(f"Summary keys differ at {path}")
            for key in left:
                visit(left[key], right[key], f"{path}/{key}")
        elif isinstance(left, list):
            if len(left) != len(right):
                raise AssertionError(f"Summary sequence length differs at {path}")
            for i, (a, b) in enumerate(zip(left, right)):
                visit(a, b, f"{path}/{i}")
        elif isinstance(left, (int, float)):
            if not np.isclose(left, right, rtol=0, atol=tolerance):
                raise AssertionError(f"Summary number differs at {path}: {left} != {right}")
            checked += 1
        elif left != right:
            raise AssertionError(f"Summary differs at {path}")
    for key, summary in actual.items():
        visit(summary, expected[key], key)
    return checked
