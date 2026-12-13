"""Check recorded source-audit rankings against a fresh exact retrieval replay.

The default selects up to three deterministic probes in each length/cohort.
Use --all to replay all 20,550 records. This helper never calls an embedding API.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

import audit
import replay

HERE = Path(__file__).resolve().parent


def compare_record(actual, expected):
    checks = 0
    for arm, values in actual.items():
        if arm == "id":
            if values != expected[arm]:
                raise AssertionError("Probe identity changed")
            continue
        if set(values) != set(expected[arm]):
            raise AssertionError(f"Record keys changed: {actual['id']}/{arm}")
        for key, value in values.items():
            reference = expected[arm][key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not np.isclose(value, reference, rtol=0, atol=1e-12):
                    raise AssertionError(f"Metric changed: {actual['id']}/{arm}/{key}")
            elif value != reference:
                raise AssertionError(f"Record changed: {actual['id']}/{arm}/{key}")
            checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Reconstructed frozen TechQA data.json")
    parser.add_argument("--all", action="store_true", help="Replay all probes instead of the small integrity sample")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    manifest = json.loads((HERE / "public-artifact-manifest.json").read_text())
    for name, row in manifest["files"].items():
        content = (HERE / name).read_bytes()
        if len(content) != row["bytes"] or hashlib.sha256(content).hexdigest() != row["sha256"]:
            raise ValueError(f"Public artifact differs from its manifest: {name}")
    probes = replay.reconstruct_probes(HERE / "probe-snapshot.json.gz", data)
    vectors, _ = replay.verify_inputs(HERE, args.data, HERE.parent / "techqa/embeddings.npz",
                                      HERE.parent / "techqa/freeze.json", probes)
    with np.load(HERE.parent / "techqa/embeddings.npz", allow_pickle=False) as saved:
        candidates = audit.transforms(data, saved["chunks"], saved["views"])
    if args.all:
        indices = list(range(len(probes)))
    else:
        groups = defaultdict(list)
        for i, probe in enumerate(probes):
            groups[(probe["kind"], probe["cohort"])].append(i)
        indices = sorted({values[position] for values in groups.values()
                          for position in {0, len(values) // 2, len(values) - 1}})
    selected = [probes[i] for i in indices]
    groups, rows = audit.evaluate(data, selected, vectors[indices], candidates)
    expected = {row["id"]: row for row in json.loads(gzip.decompress((HERE / "per-probe-results.json.gz").read_bytes()))}
    checked = sum(compare_record(row, expected[row["id"]]) for row in rows)
    if args.all:
        recorded = json.loads((HERE / "results.json").read_text())
        checked += replay.compare_summaries(groups, recorded["groups"])
    print(json.dumps({"status": "passed", "probe_records_replayed": len(rows),
                      "candidates_per_probe": len(data["chunks"]), "metric_checks": checked,
                      "scope": "all frozen probes" if args.all else "deterministic integrity sample; not the full benchmark"}))


if __name__ == "__main__":
    main()
