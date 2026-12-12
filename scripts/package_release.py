"""Validate an explicit public file set and optionally create a manifest + ZIP.

This is a conservative packaging check, not a complete sensitive-data detector.
Run from any directory: python scripts/package_release.py --output /tmp/release.zip
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "build", "dist"}
# Add new files deliberately after reviewing their contents. A directory name
# such as "results" is not sufficient to classify arbitrary JSON as public.
APPROVED_FILES = {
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
# This one reviewed binary contains only numeric public-document embeddings.
# Keep the rest of the release text-only; arbitrary binary additions still fail.
NUMERIC_ARCHIVES = {"examples/techqa/embeddings.npz": 8_000_000}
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
        if rel.as_posix() in NUMERIC_ARCHIVES:
            import numpy as np
            if file.stat().st_size > NUMERIC_ARCHIVES[rel.as_posix()]:
                problems.append(f"{rel}: numeric archive size limit exceeded")
                continue
            with np.load(file, allow_pickle=False) as arrays:
                if set(arrays.files) != {"chunks", "views", "queries"}:
                    problems.append(f"{rel}: unexpected numeric archive entries")
                    continue
                expected_rows = {"chunks": 2939, "views": 221, "queries": 60}
                if any(arrays[k].dtype != np.float32 or arrays[k].shape != (n, 384)
                       or not np.isfinite(arrays[k]).all() for k, n in expected_rows.items()):
                    problems.append(f"{rel}: unexpected embedding dtype, shape or values")
                    continue
            files.append((rel.as_posix(), file.read_bytes()))
            continue
        if file.stat().st_size > 1_000_000:
            problems.append(f"{rel}: exceeds the text-only release size limit")
            continue
        try:
            data = file.read_bytes()
            content = data.decode("utf-8")
        except UnicodeDecodeError:
            problems.append(f"{rel}: non-text content")
            continue
        for name, pattern in PATTERNS.items():
            matches = {match.group(0) for match in pattern.finditer(content)}
            allowed = PUBLIC_SOURCE_MATCHES.get(rel.as_posix(), {}).get(name, set())
            if matches - allowed:
                problems.append(f"{rel}: {name}")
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
        "scope": "Generic code, fictional examples, aggregate historical results and a public TechQA case study with numeric embeddings",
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
