import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recover_scale_archive as recovery


class ScaleArchiveTests(unittest.TestCase):
    def test_existing_wrong_archive_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scale.zip"
            output.write_bytes(b"existing local evidence")
            with patch.object(recovery.subprocess, "run") as git:
                with self.assertRaises(ValueError):
                    recovery.recover(output)
                git.assert_not_called()
            self.assertEqual(output.read_bytes(), b"existing local evidence")

    def test_history_is_verified_before_creating_archive(self):
        payload = b"scale evidence"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "scale.zip"
            with patch.object(recovery.subprocess, "run") as git:
                git.return_value.stdout = payload
                with self.assertRaises(ValueError):
                    recovery.recover(output)
                self.assertFalse(output.exists())
                with patch.object(recovery, "SHA256", hashlib.sha256(payload).hexdigest()):
                    recovery.recover(output)
            self.assertEqual(output.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
