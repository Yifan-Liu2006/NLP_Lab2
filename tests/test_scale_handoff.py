import csv
import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_scale_handoff import close, unpack


class ScaleHandoffTests(unittest.TestCase):
    def make_archive(self, directory, extra=None, digest=None):
        archive = directory / "bundle.zip"
        payload = b'{"ok": true}\n'
        manifest = io.StringIO()
        writer = csv.DictWriter(manifest, fieldnames=["path", "sha256", "bytes"])
        writer.writeheader()
        writer.writerow({"path": "evidence.json", "sha256": digest or hashlib.sha256(payload).hexdigest(),
                         "bytes": len(payload)})
        with zipfile.ZipFile(archive, "w") as bundle:
            for name, data in {
                "evidence.json": payload, "SHA256SUMS.csv": manifest.getvalue(),
                "README.md": "", "handoff_checks.json": "{}",
            }.items():
                bundle.writestr(f"B_P1_scale_for_A/{name}", data)
            if extra:
                bundle.writestr(extra, b"unexpected")
        return archive

    def test_extracts_only_verified_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, count = unpack(self.make_archive(root), root / "out")
            self.assertEqual(count, 1)
            self.assertTrue((source / "evidence.json").exists())

    def test_rejects_traversal_before_extracting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.make_archive(root, "B_P1_scale_for_A/../escape")
            with self.assertRaisesRegex(ValueError, "Unsafe ZIP"):
                unpack(archive, root / "out")
            self.assertFalse((root / "out").exists())

    def test_rejects_case_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.make_archive(root, "B_P1_scale_for_A/EVIDENCE.JSON")
            with self.assertRaisesRegex(ValueError, "Duplicate ZIP"):
                unpack(archive, root / "out")

    def test_rejects_unlisted_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = self.make_archive(root, "B_P1_scale_for_A/unknown.json")
            with self.assertRaisesRegex(ValueError, "unlisted"):
                unpack(archive, root / "out")

    def test_rejects_modified_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Manifest mismatch"):
                unpack(self.make_archive(root, digest="0" * 64), root / "out")

    def test_metric_tolerance_rejects_wrong_or_nonfinite_values(self):
        close(0.95, 0.95 + 1e-13, "metric")
        for value in (0.951, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                close(value, 0.95, "metric")


if __name__ == "__main__":
    unittest.main()
