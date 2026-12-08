import math
import tempfile
import unittest
from pathlib import Path

from src.data import discover_split, validate_dataset
from src.inference import select_prediction, validate_class_names


class DatasetValidationTests(unittest.TestCase):
    def make_split(self, base, split, classes=("happy", "sad")):
        for name in classes:
            folder = Path(base) / split / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "placeholder.jpg").write_bytes(b"not-a-real-image")

    def test_valid_class_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ("train", "val", "test"):
                self.make_split(tmp, split)
            names, counts = validate_dataset(tmp)
            self.assertEqual(names, ["happy", "sad"])
            self.assertEqual(counts["train"]["happy"], 1)

    def test_missing_split_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_split(tmp, "train")
            with self.assertRaises(FileNotFoundError):
                validate_dataset(tmp)

    def test_mismatched_class_folders_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.make_split(tmp, "train", ("happy", "sad"))
            self.make_split(tmp, "val", ("happy", "sad"))
            self.make_split(tmp, "test", ("happy", "angry"))
            with self.assertRaises(ValueError):
                validate_dataset(tmp)

    def test_empty_class_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "train" / "happy"
            folder.mkdir(parents=True)
            with self.assertRaises(ValueError):
                discover_split(Path(tmp) / "train")


class InferenceMetadataTests(unittest.TestCase):
    def test_valid_prediction_returns_matching_label_and_confidence(self):
        self.assertEqual(
            select_prediction(["happy", "sad"], [0.2, 0.8]),
            ("sad", 0.8),
        )

    def test_class_metadata_must_be_unique_and_nonempty(self):
        for invalid in [[], ["happy"], ["happy", "happy"], ["happy", " "], "happy"]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_class_names(invalid)

    def test_prediction_vector_must_match_class_count(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            select_prediction(["happy", "sad"], [1.0])

    def test_prediction_probabilities_must_be_finite_and_bounded(self):
        for invalid in [[float("nan"), 0.5], [float("inf"), 0.0], [-0.1, 1.1]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select_prediction(["happy", "sad"], invalid)

    def test_prediction_probabilities_must_sum_to_one(self):
        with self.assertRaisesRegex(ValueError, "sum to approximately 1"):
            select_prediction(["happy", "sad"], [0.2, 0.2])


if __name__ == "__main__":
    unittest.main()
