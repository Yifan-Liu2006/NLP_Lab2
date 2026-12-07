"""Check that historical evidence recovery cannot overwrite different content."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import recover_multiseed_archive as recovery


class RecoveryTests(unittest.TestCase):
    def test_existing_wrong_content_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "archive.zip"
            output.write_bytes(b"local content")
            with patch.object(recovery.subprocess, "run") as git:
                with self.assertRaises(ValueError):
                    recovery.recover(output)
                git.assert_not_called()
            self.assertEqual(output.read_bytes(), b"local content")

    def test_git_payload_is_verified_before_writing(self):
        payload = b"verified payload"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "archive.zip"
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
