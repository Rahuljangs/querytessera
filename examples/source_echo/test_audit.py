import unittest

import numpy as np

from audit import body_of, score_row, span_windows, unit


class DiagnosticIntegrity(unittest.TestCase):
    def test_character_windows_are_literal_and_deduplicated(self):
        offsets = [(0, 3), (4, 8), (9, 11), (12, 17), (18, 21)]
        self.assertEqual(span_windows(offsets, 3), [("start", 0, 11, 3), ("middle", 4, 17, 3), ("end", 9, 21, 3)])
        self.assertEqual(span_windows(offsets, 64), [("start", 0, 21, 5)])

    def test_only_added_title_is_removed(self):
        text = "Title: Original Text: body"
        self.assertEqual(body_of({"text": "Title: Original\n" + text, "start": 10, "end": 10 + len(text)}), text)
        with self.assertRaises(ValueError):
            body_of({"text": "Title\nbody", "start": 0, "end": 3})

    def test_exact_ties_use_string_id(self):
        p = {"parent_index": 0, "document_id": "d", "same_document_content_indices": [0], "any_document_content_indices": [0]}
        r = score_row(np.array([.5, .5, .1]), p, ["b", "a", "c"], ["d", "e", "f"])
        self.assertEqual(r["strict_parent_rank"], 2)
        self.assertEqual(r["top5_chunk_ids"], ["a", "b", "c"])
        self.assertEqual(r["source_minus_other_document_margin"], 0)

    def test_overlapping_duplicate_and_owner_are_distinct(self):
        p = {"parent_index": 0, "document_id": "d", "same_document_content_indices": [0, 2], "any_document_content_indices": [0, 2, 3]}
        r = score_row(np.array([.1, .7, .6, .8]), p, ["a", "b", "c", "d"], ["d", "d", "d", "e"])
        self.assertEqual(r["strict_parent_rank"], 4)
        self.assertEqual(r["same_document_content_rank"], 3)
        self.assertEqual(r["any_document_content_rank"], 1)
        self.assertEqual(r["owner_document_at_chunk_rank"], 2)
        self.assertAlmostEqual(r["source_minus_other_document_margin"], -.7)
        self.assertAlmostEqual(r["same_document_content_minus_other_document_margin"], -.2)

    def test_scaled_inputs_have_same_cosine(self):
        np.testing.assert_allclose(unit([[3, 4], [4, 3]]), unit([[30, 40], [40, 30]]))
        with self.assertRaises(ValueError):
            unit([[0, 0]])


if __name__ == "__main__":
    unittest.main()
