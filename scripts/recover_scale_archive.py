"""Restore the optional scale-analysis evidence bundle from immutable Git history."""

import argparse
import hashlib
import subprocess
from pathlib import Path

from common import ROOT


REVISION = "322808147b782114260a786e786cd6e7189b76dc"
MEMBER = "results/handoffs/B_P1_scale_for_A.zip"
SHA256 = "06560108667f3250dd7beaa4a58ef76c0a36594fe82c66a388e84ddae5bde1ff"


def recover(output):
    output = Path(output)
    if output.exists():
        content = output.read_bytes()
    else:
        content = subprocess.run(
            ["git", "show", f"{REVISION}:{MEMBER}"], cwd=ROOT,
            check=True, capture_output=True,
        ).stdout
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Scale archive checksum mismatch; no file written")
    if not output.exists():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(content)
    print(f"Verified scale archive: {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / MEMBER)
    recover(parser.parse_args().output)
