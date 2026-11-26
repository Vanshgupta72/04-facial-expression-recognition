import tempfile
import unittest
from pathlib import Path

from src.data import discover_split, validate_dataset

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

if __name__ == "__main__":
    unittest.main()
