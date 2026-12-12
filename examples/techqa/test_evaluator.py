"""Synthetic integrity checks; these fixtures are not benchmark evidence.

Run with ``python -m unittest discover -s examples/techqa -p test_evaluator.py``.
Only the notebook's numpy, rank-bm25 and querytessera dependencies are needed.
No public evaluation questions, embeddings or results are loaded.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import evaluate as evaluator


class EvaluatorIntegrityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="querytessera-integrity-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data_path = self.root / "data.json"
        self.embeddings_path = self.root / "embeddings.npz"
        self.freeze_path = self.root / "freeze.json"
        words = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta")
        self.data = {
            "chunks": [{"id": f"c{i}", "document_id": f"d{i}",
                        "text": f"{word} installation and maintenance instructions"}
                       for i, word in enumerate(words)],
            "views": [
                {"text": "How do I install alpha?", "document_id": "d0", "support_ids": ["c0"]},
                {"text": "How do I install beta?", "document_id": "d1", "support_ids": ["c1"]},
            ],
            "queries": [
                {"id": "dev", "text": "alpha installation", "document_id": "d0",
                 "split": "dev", "support_ids": ["c0"]},
                {"id": "test", "text": "beta installation", "document_id": "d1",
                 "split": "test", "support_ids": ["c1"]},
                {"id": "missing", "text": "beta boundary-spanning answer", "document_id": "d1",
                 "split": "test", "support_ids": []},
                {"id": "witness", "text": "gamma installation", "document_id": "d2",
                 "split": "witness", "support_ids": ["c2"]},
            ],
            "protocol": {"fixture": "invented integrity test, not performance evidence"},
        }
        self._write_data()
        # Orthogonal fixtures make aligned source/view vectors invariant to alpha;
        # the tests assert public outcomes, never internal transformed coordinates.
        basis = np.eye(len(words))
        np.savez(self.embeddings_path, chunks=basis, views=basis[:2],
                 queries=basis[[0, 1, 1, 2]])

    def _write_data(self) -> None:
        self.data_path.write_text(json.dumps(self.data), encoding="utf-8")

    def _load(self) -> evaluator.Inputs:
        return evaluator.load_inputs(self.data_path, self.embeddings_path)

    def _freeze(self) -> tuple[evaluator.Inputs, dict, dict]:
        inputs = self._load()
        freeze, dev = evaluator.develop(inputs, self.freeze_path)
        return inputs, freeze, dev

    def test_empty_supports_stay_in_denominator_for_all_arms(self) -> None:
        inputs, freeze, _ = self._freeze()
        report = evaluator.evaluate_frozen(inputs, freeze)["splits"]["test"]
        self.assertEqual(report["query_count"], 2)
        self.assertEqual(report["coverage"]["queries_with_support_labels"], 1)
        self.assertEqual(report["coverage"]["queries_without_support_labels"], 1)
        self.assertEqual(report["coverage"]["support_hit_ceiling"], 0.5)
        self.assertEqual(set(report["arms"]), {
            "dense", "bm25", "support_linked", "document_wide", "question_channel",
            "rrf", "rrf_support_linked",
        })
        for name, arm in report["arms"].items():
            with self.subTest(arm=name):
                self.assertEqual(set(arm["per_query"]), {"test", "missing"})
                for metric in ("support_hit1", "support_hit5", "support_mrr10"):
                    self.assertEqual(arm["per_query"]["missing"][metric], 0.0)
                    expected = sum(q[metric] for q in arm["per_query"].values()) / 2
                    self.assertEqual(arm["mean"][metric], expected)
                self.assertLessEqual(arm["mean"]["support_hit5"], 0.5)

    def test_frozen_inputs_and_configuration_cannot_change(self) -> None:
        inputs, freeze, _ = self._freeze()
        for field, changed in (("hashes", {}), ("settings", {}), ("dependencies", {}),
                               ("implementation_sha256", {}),
                               ("selected_alpha", 0.9)):
            with self.subTest(field=field):
                altered = copy.deepcopy(freeze)
                altered[field] = changed
                with self.assertRaises(ValueError):
                    evaluator.evaluate_frozen(inputs, altered)
        # Also verify rejection of a real artifact mutation, not just a bad lock.
        self.data["protocol"]["changed_after_freeze"] = True
        self._write_data()
        with self.assertRaisesRegex(ValueError, "hash changed"):
            evaluator.evaluate_frozen(self._load(), freeze)

    def test_same_version_implementation_change_rejects_frozen_run(self) -> None:
        # Isolate a copy of source files: never mutate the installed package.
        installed_root = Path(evaluator.querytessera_package.__file__).resolve().parent
        package_root = self.root / "relocated-package" / "querytessera"
        package_root.mkdir(parents=True)
        for name in ("__init__.py", "ranking.py"):
            (package_root / name).write_bytes((installed_root / name).read_bytes())
        with patch.object(evaluator.querytessera_package, "__file__", str(package_root / "__init__.py")):
            inputs, freeze, _ = self._freeze()
            self.assertEqual(set(freeze["implementation_sha256"]), {
                "querytessera/__init__.py", "querytessera/ranking.py",
            })
            evaluator.verify_freeze(inputs, freeze)
            ranking = package_root / "ranking.py"
            ranking.write_bytes(ranking.read_bytes() + b"\n# same-version implementation change\n")
            self.assertEqual(freeze["dependencies"], evaluator.dependencies())
            with self.assertRaisesRegex(ValueError, "implementation source changed"):
                evaluator.evaluate_frozen(inputs, freeze)

    def test_witness_documents_cannot_receive_question_views(self) -> None:
        self.data["views"].append({
            "text": "How do I install gamma?", "document_id": "d2", "support_ids": ["c2"],
        })
        self._write_data()
        with self.assertRaisesRegex(ValueError, "witness source documents must remain unaugmented"):
            self._load()

    def test_development_ties_choose_smallest_alpha_and_replay(self) -> None:
        inputs, freeze, dev = self._freeze()
        values = [row["support_hit5"] for row in dev["development_grid"].values()]
        self.assertEqual(len(set(values)), 1, "fixture must actually exercise a selection tie")
        self.assertEqual(freeze["selected_alpha"], min(evaluator.ALPHAS))
        self.assertEqual(len(dev["dev"]["arms"]), 7)
        replay_freeze, replay_dev = evaluator.develop(inputs, self.freeze_path)
        self.assertEqual(replay_freeze, freeze)
        self.assertEqual(replay_dev, dev)
        frozen_results = evaluator.evaluate_frozen(inputs, freeze)
        self.assertEqual(frozen_results, evaluator.evaluate_frozen(inputs, freeze))


if __name__ == "__main__":
    unittest.main()
