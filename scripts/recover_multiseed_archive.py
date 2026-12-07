"""Recover the removed evidence archive from Git history, verifying its hash."""

import argparse
import hashlib
import subprocess
from pathlib import Path

from common import ROOT


REVISION = "2ddca5f"
MEMBER = "results/handoffs/B_multiseed_for_A.zip"
SHA256 = "1b429582c6fc681189fc69c94f2a277017261e62036f390b1360f270ab1eb668"


def recover(output):
    output = Path(output)
    if output.exists():
        content = output.read_bytes()
    else:
        content = subprocess.run(
            ["git", "show", f"{REVISION}:{MEMBER}"],
            cwd=ROOT, check=True, capture_output=True,
        ).stdout
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Historical archive SHA256 mismatch; no file written.")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    print(f"Verified historical archive: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "artifacts/historical_handoffs/B_multiseed_for_A.zip",
    )
    recover(parser.parse_args().output)
