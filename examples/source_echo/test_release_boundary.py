"""Keep large public replay artifacts inside the reviewed release boundary."""
import gzip
import importlib.util
import io
import json
from pathlib import Path
import unittest
import zipfile

import numpy as np

SPEC = importlib.util.spec_from_file_location("package_release", Path(__file__).resolve().parents[2] / "scripts/package_release.py")
release = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release)


def numeric_archive(**arrays):
    output = io.BytesIO()
    np.savez_compressed(output, **arrays)
    return output.getvalue()


class ReleaseBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"max_bytes": 20_000, "shapes": {"probes": (2, 2)}}

    def test_expected_finite_float32_passes(self):
        release.validate_numeric_archive(numeric_archive(probes=np.eye(2, dtype=np.float32)), self.spec)

    def test_extra_zip_member_is_rejected(self):
        output = io.BytesIO(numeric_archive(probes=np.eye(2, dtype=np.float32)))
        with zipfile.ZipFile(output, "a") as archive:
            archive.writestr("unexpected.txt", "unreviewed")
        with self.assertRaisesRegex(ValueError, "entries"):
            release.validate_numeric_archive(output.getvalue(), self.spec)

    def test_reviewed_archive_fingerprint_cannot_drift(self):
        data = numeric_archive(probes=np.eye(2, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "reviewed bytes"):
            release.validate_numeric_archive(data, {**self.spec, "sha256": "0" * 64})

    def test_wrong_dtype_shape_and_nonfinite_are_rejected(self):
        for values in [np.eye(2, dtype=np.float64), np.ones((1, 2), dtype=np.float32),
                       np.array([[1, 0], [np.nan, 1]], dtype=np.float32),
                       np.array([["a", "b"], ["c", "d"]], dtype=object)]:
            with self.subTest(dtype=str(values.dtype), shape=values.shape):
                with self.assertRaises(ValueError):
                    release.validate_numeric_archive(numeric_archive(probes=values), self.spec)

    def test_uncompressed_numeric_budget_is_enforced(self):
        # Compressible zeros must not bypass a small expected array's bound.
        with self.assertRaisesRegex(ValueError, "decompressed size"):
            release.validate_numeric_archive(numeric_archive(probes=np.zeros((100, 100), dtype=np.float32)), self.spec)

    def test_gzip_decompression_is_bounded(self):
        spec = {"max_bytes": 1000, "max_decoded_bytes": 50, "kind": "probe_snapshot"}
        with self.assertRaisesRegex(ValueError, "decompressed JSON size"):
            release.decode_compressed_json(gzip.compress(b" " * 1000), spec)

    def test_compressed_json_is_parsed_and_scanned(self):
        # Fictional constructed text demonstrates that compression cannot hide
        # a credential assignment from the ordinary release scan.
        sentinel = "api" + "_key=" + chr(34) + "fictional" + "_token12" + chr(34)
        snapshot = {"reconstructed_probes_sha256": "0" * 64,
                    "key_order_by_kind": {}, "probes": [{} for _ in range(20550)]}
        snapshot["probes"][0]["unexpected_note"] = sentinel
        data = gzip.compress(json.dumps(snapshot).encode())
        spec = {key: value for key, value in release.COMPRESSED_JSON["examples/source_echo/probe-snapshot.json.gz"].items() if key != "sha256"}
        content = release.decode_compressed_json(data, spec)
        self.assertIn("credential-assignment", release.scan_text("examples/source_echo/probe-snapshot.json.gz", content))

    def test_source_text_and_nonfinite_json_are_rejected(self):
        snapshot = {"reconstructed_probes_sha256": "0" * 64,
                    "key_order_by_kind": {}, "probes": [{"text": "unreviewed"} for _ in range(20550)]}
        spec = {key: value for key, value in release.COMPRESSED_JSON["examples/source_echo/probe-snapshot.json.gz"].items() if key != "sha256"}
        with self.assertRaisesRegex(ValueError, "snapshot schema"):
            release.decode_compressed_json(gzip.compress(json.dumps(snapshot).encode()), spec)
        with self.assertRaises(ValueError):
            release.decode_compressed_json(gzip.compress(b"NaN"), {"max_bytes": 100, "max_decoded_bytes": 100, "kind": "probe_results"})


if __name__ == "__main__":
    unittest.main()
