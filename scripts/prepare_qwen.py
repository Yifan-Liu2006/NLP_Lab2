import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

from common import ROOT, canonical_sha256, file_sha256, write_json


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "LICENSE", "README.md")
DESTINATION = ROOT / "artifacts" / "pretrained" / "qwen2.5-0.5b-instruct" / REVISION


def download_file(entry, destination):
    path = destination / entry["path"]
    if path.exists():
        verify_file(path, entry)
        return
    partial = path.with_name(path.name + ".partial")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > entry["size"]:
            raise ValueError(f"Partial file exceeds expected size: {path.name}")
        if offset == entry["size"]:
            verify_file(partial, entry)
            partial.rename(path)
            return
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{entry['path']}"
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"})
            with urllib.request.urlopen(request, timeout=45) as response:
                if offset and (response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-")):
                    raise ValueError("Server did not honor resumed range")
                with partial.open("ab") as output:
                    progress = offset
                    reported = progress // (64 * 1024 ** 2)
                    while chunk := response.read(4 * 1024 ** 2):
                        output.write(chunk)
                        progress += len(chunk)
                        if progress // (64 * 1024 ** 2) > reported:
                            reported = progress // (64 * 1024 ** 2)
                            print(json.dumps({"file": path.name, "downloaded": progress, "bytes": entry["size"]}), flush=True)
            verify_file(partial, entry)
            partial.rename(path)
            print(f"Verified: {path.name}", flush=True)
            return
        except (OSError, TimeoutError) as error:
            print(json.dumps({"file": path.name, "attempt": attempt + 1, "error": str(error)}), flush=True)
            if attempt == 4:
                raise
            time.sleep(2)


def verify_file(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Unexpected file size: {path}")
    if "lfs" in entry:
        if file_sha256(path) != entry["lfs"]["oid"]:
            raise ValueError(f"Official LFS checksum mismatch: {path}")
    else:
        content = path.read_bytes()
        digest = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if digest != entry["oid"]:
            raise ValueError(f"Official Git blob checksum mismatch: {path}")


def prepare():
    url = f"https://huggingface.co/api/models/{MODEL_ID}/tree/{REVISION}?recursive=true"
    with urllib.request.urlopen(url, timeout=45) as response:
        entries = {entry["path"]: entry for entry in json.load(response) if entry["type"] == "file"}
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download_file(entries[name], DESTINATION)
    identity = {
        "model_id": MODEL_ID, "revision": REVISION, "license": "Apache-2.0",
        "source_url": f"https://huggingface.co/{MODEL_ID}/tree/{REVISION}",
        "local_path": DESTINATION.relative_to(ROOT).as_posix(),
        "files_sha256": {name: file_sha256(DESTINATION / name) for name in FILES},
        "file_bytes": {name: (DESTINATION / name).stat().st_size for name in FILES},
        "official_file_identities": {name: entries[name] for name in FILES},
    }
    output = ROOT / "results" / "pretrained_resources" / "qwen2.5-0.5b-instruct"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", {**identity, "resource_version": canonical_sha256(identity)})
    print(json.dumps({"status": "verified", "path": str(DESTINATION), "manifest": str(output / "manifest.json")}), flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description="Download pinned official Qwen resources and verify Git/LFS identities").parse_args()
    prepare()
