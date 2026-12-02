import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from common import ROOT, canonical_sha256, file_sha256, read_json, read_rows, write_json


SOURCE_URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.zh.vec"
SOURCE_BYTES = 861327482


def download(target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != SOURCE_BYTES:
            raise ValueError("Existing vector file has an unexpected size")
        return
    partial = target.with_suffix(".vec.partial")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == SOURCE_BYTES:
            partial.rename(target)
            return
        if offset > SOURCE_BYTES:
            raise ValueError("Partial download exceeds expected source size")
        try:
            request = urllib.request.Request(SOURCE_URL, headers={"Range": f"bytes={offset}-"})
            with urllib.request.urlopen(request, timeout=45) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Server did not honor the requested download range")
                if not response.headers["Content-Range"].endswith(f"/{SOURCE_BYTES}"):
                    raise ValueError("Source size changed; re-register the external resource")
                with partial.open("ab") as output:
                    progress = offset
                    reported = progress // (64 * 1024 ** 2)
                    while chunk := response.read(4 * 1024 ** 2):
                        output.write(chunk)
                        progress += len(chunk)
                        if progress // (64 * 1024 ** 2) > reported:
                            reported = progress // (64 * 1024 ** 2)
                            print(json.dumps({"downloaded_bytes": progress, "total_bytes": SOURCE_BYTES}), flush=True)
            if partial.stat().st_size == SOURCE_BYTES:
                partial.rename(target)
                return
        except (OSError, TimeoutError) as error:
            print(json.dumps({"download_attempt": attempt + 1, "error": str(error)}), flush=True)
            if attempt == 4:
                raise
            time.sleep(2)
    raise ValueError("Incomplete vector download")


def prepare(source, output, word_dir, seed):
    if output.exists():
        raise FileExistsError("Embedding output already exists; use its registered manifest or a new output path")
    word_manifest = read_json(word_dir / "manifest.json")
    vocabulary = read_json(word_dir / "neural_word_vocab.json")["word_to_id"]
    if file_sha256(word_dir / "neural_word_vocab.json") != word_manifest["artifacts_sha256"]["neural_word_vocab.json"]:
        raise ValueError("Public vocabulary checksum mismatch")
    dimension = 300
    matrix = np.random.default_rng(seed).uniform(-0.05, 0.05, (len(vocabulary), dimension)).astype(np.float32)
    matrix[0] = 0
    covered = np.zeros(len(vocabulary), dtype=np.bool_)
    with source.open(encoding="utf-8", errors="strict") as vectors:
        declared_rows, actual_dimension = map(int, vectors.readline().split())
        if (declared_rows, actual_dimension) != (332647, dimension):
            raise ValueError("Unexpected official vector header")
        seen_rows = 0
        for line_number, line in enumerate(vectors, 2):
            word, separator, values = line.rstrip("\r\n").partition(" ")
            if not separator:
                raise ValueError(f"Invalid vector line: {line_number}")
            seen_rows += 1
            word_id = vocabulary.get(word)
            if word_id is None or word_id < 2:
                continue
            if covered[word_id]:
                raise ValueError(f"Duplicate matched source word: {word!r}")
            vector = np.fromstring(values, sep=" ", dtype=np.float32)
            if vector.shape != (dimension,) or not np.isfinite(vector).all():
                raise ValueError(f"Invalid matched vector: {word!r}")
            matrix[word_id] = vector
            covered[word_id] = True
    if seen_rows != declared_rows:
        raise ValueError("Source vector row count differs from header")
    output.mkdir(parents=True)
    np.save(output / "matrix.npy", matrix, allow_pickle=False)
    np.save(output / "covered.npy", covered, allow_pickle=False)
    report = {
        "vocabulary_size_excluding_specials": len(vocabulary) - 2,
        "covered_vocabulary_words": int(covered.sum()),
        "vocabulary_coverage": float(covered.sum() / (len(vocabulary) - 2)),
        "splits": {},
    }
    for name, selected in (("covered", covered), ("uncovered_non_padding", ~covered & (np.arange(len(vocabulary)) > 0))):
        norms = np.linalg.norm(matrix[selected], axis=1)
        report[f"{name}_vector_l2_norm"] = {
            "mean": float(norms.mean()), "p50": float(np.quantile(norms, 0.5)), "p95": float(np.quantile(norms, 0.95))
        } if len(norms) else None
    for split in ("train", "val", "test"):
        total = 0
        effective_matches = 0
        for row in read_rows(word_dir / f"{split}.tokens.jsonl"):
            for token in row["tokens"]:
                word_id = vocabulary.get(token, 1)
                total += 1
                effective_matches += bool(covered[word_id])
        report["splits"][split] = {
            "total_tokens_before_truncation": total,
            "tokens_with_loaded_external_vector": effective_matches,
            "effective_token_coverage": effective_matches / total,
            "definition": "Tokens mapped to a public vocabulary entry with an exact external vector match; public UNK counts as uncovered",
        }
    write_json(output / "coverage.json", report)
    identity = {
        "resource_id": "fasttext-wiki-zh-300d",
        "source_url": SOURCE_URL,
        "source_page": "https://fasttext.cc/docs/en/pretrained-vectors.html",
        "license": "CC-BY-SA-3.0",
        "source_file": source.relative_to(ROOT).as_posix(),
        "source_bytes": source.stat().st_size,
        "source_sha256": file_sha256(source),
        "source_rows": seen_rows,
        "dimension": dimension,
        "word_cache_version": word_manifest["word_cache_version"],
        "vocabulary_sha256": file_sha256(word_dir / "neural_word_vocab.json"),
        "oov_seed": seed,
        "numpy_version": np.__version__,
        "oov_initialization": "numpy.default_rng(seed).uniform(-0.05, 0.05), float32; PAD zero",
        "matching": "exact token match, no normalization, no subword synthesis, no vector normalization",
        "implementation_sha256": file_sha256(Path(__file__)),
        "artifacts_sha256": {name: file_sha256(output / name) for name in ("matrix.npy", "covered.npy", "coverage.json")},
    }
    write_json(output / "manifest.json", {**identity, "embedding_version": canonical_sha256(identity)})
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download official external Chinese vectors and align them with the public train-only vocabulary")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts" / "embeddings" / "raw" / "wiki.zh.vec")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "embeddings" / "fasttext_wiki_zh_300d_s42")
    parser.add_argument("--word-dir", type=Path, default=ROOT / "data" / "word_cache")
    parser.add_argument("--oov-seed", type=int, default=42)
    arguments = parser.parse_args()
    if arguments.download:
        download(arguments.source)
    if not arguments.download_only:
        prepare(arguments.source, arguments.output, arguments.word_dir, arguments.oov_seed)
