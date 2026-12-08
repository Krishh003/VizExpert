import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


import cv2 as cv
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class InspectionTests(unittest.TestCase):
    def inspect(self, case, photo):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "inspect_parts.py"),
                    str(ROOT / "data" / case),
                    "--photo",
                    photo,
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertGreater((output / "overlay.jpg").stat().st_size, 0)
            with (output / "parts.csv").open(newline="", encoding="utf-8") as report:
                return {int(row["id"]): row["status"] for row in csv.DictReader(report)}

    def test_same_view_identifies_missing_fastener_and_reports_every_id(self):
        parts = self.inspect("case1", "BG_00_TestImage.png")
        self.assertEqual(len(parts), 32)
        self.assertEqual(parts[24], "absent")
        for label in (22, 23, 25, 26):
            self.assertEqual(parts[label], "present")
        self.assertEqual(parts[31], "not inspectable")

    def test_cad_only_view_distinguishes_empty_holes_from_fasteners(self):
        parts = self.inspect("case2", "BG_00.png")
        self.assertEqual(len(parts), 32)
        for label in (28, 29):
            self.assertEqual(parts[label], "present")
        for label in (30, 31):
            self.assertEqual(parts[label], "absent")

    def test_rotated_front_fastener_remains_present(self):
        parts = self.inspect("case1", "BG_00_TestImage2.png")
        self.assertEqual(parts[10], "present")
        self.assertEqual(parts[24], "present")

    def test_unaligned_photo_does_not_report_parts_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = Path(directory) / "blank.png"
            self.assertTrue(cv.imwrite(str(photo), np.zeros((3024, 4032), dtype=np.uint8)))
            parts = self.inspect("case1", photo)
        self.assertEqual(parts[24], "uncertain")
        self.assertEqual(parts[2], "uncertain")
        self.assertNotIn("absent", parts.values())


    def test_dark_cover_does_not_count_as_a_missing_fastener(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = Path(directory) / "covered.png"
            source = cv.imread(str(ROOT / "data" / "case1" / "BG_00.png"))
            source[845:1210, 2615:2980] = 8
            self.assertTrue(cv.imwrite(str(photo), source))
            parts = self.inspect("case1", photo)
        self.assertEqual(parts[10], "uncertain")
        self.assertEqual(parts[24], "uncertain")
        self.assertEqual(parts[23], "present")



    def test_all_part_calls_match_visually_reviewed_examples(self):
        truth = json.loads((ROOT / "tests" / "ground_truth.json").read_text(encoding="utf-8"))
        for case, review in truth.items():
            for photo, statuses in review["photos"].items():
                with self.subTest(case=case, photo=photo):
                    expected = {
                        part_id: status
                        for status, ids in statuses.items()
                        for part_id in ids
                    }
                    expected.update(dict.fromkeys(review["not_inspectable"], "not inspectable"))
                    self.assertEqual(set(expected), set(range(1, 33)))
                    actual = self.inspect(case, photo)
                    differences = {
                        part_id: (status, actual.get(part_id))
                        for part_id, status in expected.items()
                        if status != actual.get(part_id)
                    }
                    self.assertEqual(differences, {})


    def test_side_blob_separated_from_enclosure_is_uncertain(self):
        from inspect_parts import Region, side_fastener_evidence

        body = Region(
            np.array([[[100, 20]], [[190, 20]], [[190, 155]], [[100, 155]]], dtype=np.int32),
            (100, 20, 91, 136),
            np.full((136, 91), 255, dtype=np.uint8),
        )
        bolt = Region(
            np.array([[[80, 65]], [[99, 65]], [[99, 105]], [[80, 105]]], dtype=np.int32),
            (80, 65, 20, 41),
            np.full((41, 20), 255, dtype=np.uint8),
        )
        photo = np.full((180, 220, 3), (182, 206, 225), dtype=np.uint8)
        photo[20:156, 100:191] = (85, 85, 85)
        photo[65:106, 80:94] = (85, 85, 85)

        result, _ = side_fastener_evidence(bolt, body, photo)
        self.assertEqual(result[0], "uncertain")
