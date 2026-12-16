"""Validate an explicit public file set and optionally create a manifest + ZIP.

This is a conservative packaging check, not a complete sensitive-data detector.
Run from any directory: python scripts/package_release.py --output /tmp/release.zip
"""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "dist"}
# Add new files deliberately after reviewing their contents. A directory name
# such as "results" is not sufficient to classify arbitrary JSON as public.
APPROVED_FILES = {
    "examples/source_echo/README.md", "examples/source_echo/PROTOCOL.md",
    "examples/source_echo/requirements.txt", "examples/source_echo/case-audit.json",
    "examples/source_echo/historical-aggregates.json",
    "examples/source_echo/independent-audit-verification.json",
    "examples/source_echo/independent-uncertainty-verification.json",
    "examples/source_echo/title-prefix-label-sensitivity.json",
    "examples/source_echo/source_echo_audit.ipynb", "examples/source_echo/notebook-execution.json",
    "examples/source_echo/audit.py", "examples/source_echo/replay.py",
    "examples/source_echo/test_audit.py", "examples/source_echo/verify_replay.py",
    "examples/source_echo/test_release_boundary.py",
    "examples/source_echo/protocol-lock.json", "examples/source_echo/pre-score-protocol-lock-v1.json",
    "examples/source_echo/pre-score-amendments.json", "examples/source_echo/embedding-provenance.json",
    "examples/source_echo/probe-snapshot.json.gz", "examples/source_echo/probe-embeddings.npz",
    "examples/source_echo/results.json", "examples/source_echo/per-probe-results.json.gz",
    "examples/source_echo/public-artifact-manifest.json",
    "examples/techqa/README.md", "examples/techqa/querytessera_public_demo.ipynb",
    "examples/techqa/case-audit.json", "examples/techqa/independent-results-verification.json",
    "examples/techqa/notebook-execution.json", "assets/techqa-scorecard.svg", "assets/techqa-paired.svg",
    "examples/techqa/APACHE-2.0.txt", "examples/techqa/ATTRIBUTION.txt",
    "examples/techqa/PROTOCOL.md", "examples/techqa/prepare_sources.py",
    "examples/techqa/prepare.py", "examples/techqa/embed.py", "examples/techqa/evaluate.py",
    "examples/techqa/replay.py", "examples/techqa/plot.py", "examples/techqa/test_evaluator.py",
    "examples/techqa/snapshot.json", "examples/techqa/embeddings.npz",
    "examples/techqa/embedding-provenance.json", "examples/techqa/generation-provenance.json",
    "examples/techqa/freeze.json", "examples/techqa/dev_results.json", "examples/techqa/results.json",
    "examples/techqa/requirements.txt", "examples/techqa/requirements-regenerate.txt",
    "examples/retrieve.py",
    "LICENSE", "MANIFEST.in", ".github/workflows/release.yml",
    "src/querytessera/index.py", "tests/test_index.py",
    ".github/workflows/tests.yml", ".gitignore", "README.md", "pyproject.toml",
    "CONTRIBUTING.md", "SECURITY.md", "docs/diagrams/architecture.dot", "docs/diagrams/architecture.svg",
    "docs/diagrams/overview.svg",
    "docs/architecture.md", "docs/evaluation.md", "docs/related-work.md",
    "docs/release-notes.md", "docs/results.md", "examples/demo.py",
    "prompts/generate-query-views.md", "results/private-agent.json",
    "results/private-retrieval.json", "results/scifact.json",
    "scripts/package_release.py", "scripts/plot_results.py",
    "src/querytessera/__init__.py", "src/querytessera/_validation.py",
    "src/querytessera/metrics.py", "src/querytessera/ranking.py",
    "src/querytessera/vectors.py", "tests/test_metrics.py",
    "tests/test_ranking.py", "tests/test_support_links.py",
    "tests/test_vectors.py", "assets/retrieval-results.svg",
}
# These reviewed archives contain only numeric public-document embeddings.
# Entries, decompressed sizes, shapes and dtypes are explicit per artifact.
NUMERIC_ARCHIVES = {
    "examples/techqa/embeddings.npz": {
        "max_bytes": 8_000_000,
        "sha256": "93d6a45859210285e2148743ffbe05d04596ec564becffedd614cdb7887e35a7",
        "shapes": {"chunks": (2939, 384), "views": (221, 384), "queries": (60, 384)},
    },
    "examples/source_echo/probe-embeddings.npz": {
        "max_bytes": 32_000_000,
        "sha256": "d0e7360a6d35512affd6274e371648455461955c70e161c06c2e729f897493ab",
        "shapes": {"probes": (20550, 384)},
    },
}
# Only these two reviewed JSON archives may exceed the text-only byte budget.
# Decompressed UTF-8 is parsed and scanned with the same rules as ordinary text.
COMPRESSED_JSON = {
    "examples/source_echo/probe-snapshot.json.gz": {
        "max_bytes": 1_000_000, "max_decoded_bytes": 16_000_000, "kind": "probe_snapshot",
        "sha256": "383806b19bb4e08d78b35fcba707f27bbf3a76930b5666f771a7b103519f08cf",
    },
    "examples/source_echo/per-probe-results.json.gz": {
        "max_bytes": 4_000_000, "max_decoded_bytes": 100_000_000, "kind": "probe_results",
        "sha256": "02c25a8bb37d50f6774e484b315a6a0c01f706e46ff3f2565f1e399768343b98",
    },
}
# A literal example account in the SHA-pinned public IBM/NVIDIA source, not a
# local user path. Preserve exact support quotes; permit only this one match.
PUBLIC_SOURCE_MATCHES = {
    "examples/techqa/snapshot.json": {"absolute-user-path": {"/home/joe/"}},
    "scripts/package_release.py": {"absolute-user-path": {"/home/joe/"}},
}
PATTERNS = {
    "absolute-user-path": re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+/"),
    "private-key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "provider-secret": re.compile(r"(?:AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[0-9A-Za-z]{25,}|glpat-[0-9A-Za-z_-]{15,})"),
    "credential-assignment": re.compile(r'''(?i)(?:password|api_key|access_token|client_secret)\s*[:=]\s*["'][^"'\s]{8,}["']'''),
    "database-connection": re.compile(r"(?:postgres(?:ql)?|mongodb(?:\+srv)?)://[^\s]+", re.I),
    "email-address": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
}


def validate_numeric_archive(data, spec):
    """Validate the same bytes that will be packaged; reject extra ZIP entries."""
    import numpy as np
    if len(data) > spec["max_bytes"]:
        raise ValueError("numeric archive size limit exceeded")
    if "sha256" in spec and hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("numeric archive differs from its reviewed bytes")
    shapes = spec["shapes"]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        if sorted(entry.filename for entry in entries) != sorted(key + ".npy" for key in shapes):
            raise ValueError("unexpected numeric archive entries")
        for entry in entries:
            shape = shapes[entry.filename[:-4]]
            # NPY headers have a small bounded allowance beyond float32 data.
            if entry.file_size > 4 * shape[0] * shape[1] + 4096:
                raise ValueError("numeric archive decompressed size limit exceeded")
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        for key, shape in shapes.items():
            array = arrays[key]
            if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
                raise ValueError("unexpected embedding dtype, shape or values")


def decode_compressed_json(data, spec):
    if len(data) > spec["max_bytes"]:
        raise ValueError("compressed JSON size limit exceeded")
    if "sha256" in spec and hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError("compressed JSON differs from its reviewed bytes")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        decoded = stream.read(spec["max_decoded_bytes"] + 1)
    if len(decoded) > spec["max_decoded_bytes"]:
        raise ValueError("decompressed JSON size limit exceeded")
    content = decoded.decode("utf-8")
    value = json.loads(content, parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)))
    if spec["kind"] == "probe_snapshot":
        if (not isinstance(value, dict)
                or set(value) != {"reconstructed_probes_sha256", "key_order_by_kind", "probes"}
                or len(value["probes"]) != 20550
                or any(not isinstance(row, dict) or "text" in row for row in value["probes"])):
            raise ValueError("unexpected source-probe snapshot schema")
    elif spec["kind"] == "probe_results":
        expected = {"id", "dense", "support_linked", "document_wide", "bm25"}
        if (not isinstance(value, list) or len(value) != 20550
                or any(not isinstance(row, dict) or set(row) != expected for row in value)):
            raise ValueError("unexpected per-probe result schema")
    else:
        raise ValueError("unapproved compressed JSON kind")
    return content


def scan_text(relative_path, content):
    problems = set()

    def scan(value):
        for name, pattern in PATTERNS.items():
            matches = {match.group(0) for match in pattern.finditer(value)}
            allowed = PUBLIC_SOURCE_MATCHES.get(relative_path, {}).get(name, set())
            if matches - allowed:
                problems.add(name)

    scan(content)
    if relative_path.endswith((".json", ".json.gz", ".ipynb")):
        # Scan decoded strings too: JSON escaping must not conceal a path or
        # credential assignment inside a notebook cell or nested JSON value.
        def visit(value):
            if isinstance(value, str):
                scan(value)
            elif isinstance(value, list):
                for child in value:
                    visit(child)
            elif isinstance(value, dict):
                for key, child in value.items():
                    scan(key)
                    if isinstance(child, str):
                        scan(key + "=" + json.dumps(child))
                    visit(child)
        visit(json.loads(content, parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item))))
    return sorted(problems)


def approved_files():
    files = []
    problems = []
    for file in sorted(ROOT.rglob("*")):
        rel = file.relative_to(ROOT)
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if file.is_symlink():
            problems.append(f"{rel}: symlinks are excluded")
            continue
        if not file.is_file():
            continue
        if rel.as_posix() not in APPROVED_FILES | {"release-manifest.json"}:
            problems.append(f"{rel}: file type/path is not approved")
            continue
        if any(part.startswith(".") and part not in {".github", ".gitignore"} for part in rel.parts):
            problems.append(f"{rel}: unexpected hidden file")
            continue
        data = file.read_bytes()
        if rel.as_posix() in NUMERIC_ARCHIVES:
            try:
                validate_numeric_archive(data, NUMERIC_ARCHIVES[rel.as_posix()])
            except (ValueError, OSError, zipfile.BadZipFile) as error:
                problems.append(f"{rel}: {error}")
                continue
            files.append((rel.as_posix(), data))
            continue
        compressed = COMPRESSED_JSON.get(rel.as_posix())
        if not compressed and len(data) > 1_000_000:
            problems.append(f"{rel}: exceeds the text-only release size limit")
            continue
        try:
            content = decode_compressed_json(data, compressed) if compressed else data.decode("utf-8")
        except (UnicodeDecodeError, ValueError, OSError) as error:
            problems.append(f"{rel}: invalid text or compressed JSON: {error}")
            continue
        problems.extend(f"{rel}: {name}" for name in scan_text(rel.as_posix(), content))
        if file.suffix == ".json":
            json.loads(content, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        if rel.name != "release-manifest.json":
            files.append((rel.as_posix(), data))
    missing = APPROVED_FILES - {rel for rel, _ in files}
    if missing:
        problems.append("Missing approved files: " + ", ".join(sorted(missing)))
    if problems:
        raise SystemExit("Release check failed:\n" + "\n".join(problems))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Create a ZIP outside the source directory; refuse to overwrite.")
    args = parser.parse_args()
    if args.output:
        output = args.output.resolve()
        if output.is_relative_to(ROOT):
            parser.error("Write the ZIP outside the source folder.")
        if output.exists():
            parser.error("Output already exists; choose a new path.")
    files = approved_files()
    manifest = {
        "project": "QueryTessera",
        "scope": "Generic code, fictional examples, aggregate historical results and public TechQA question and source-retrievability studies with numeric embeddings",
        "manifest_excludes_itself": True,
        "files": [{"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for rel, data in files],
    }
    manifest_path = ROOT / "release-manifest.json"
    if not args.output:
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise SystemExit("Release manifest differs from current files; rebuild the release.")
        print(f"Release check passed: {len(files)} approved files. No archive created.")
        return
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode()
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel, data in files + [("release-manifest.json", manifest_bytes)]:
            entry = zipfile.ZipInfo("querytessera/" + rel, date_time=(2026, 12, 12, 0, 0, 0))
            entry.external_attr = 0o644 << 16
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, data)
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist()) == len(files) + 1
        for rel, data in files:
            assert archive.read("querytessera/" + rel) == data
    manifest_path.write_bytes(manifest_bytes)
    print(f"Release check passed: {len(files)} approved files plus manifest.")
    print(f"Archive: {output.name}; SHA256: {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
