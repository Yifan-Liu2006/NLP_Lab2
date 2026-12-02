import hashlib

import numpy as np
import torch


def tensor_sha256(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_external_embeddings(config, root, word_dir, read_json, file_sha256, canonical_sha256):
    source = config["embedding_source"]
    if source is None:
        if not config["embedding_trainable"]:
            raise ValueError("Random frozen embeddings are not a registered experiment")
        return None, None
    manifest_path = root / source["manifest"]
    manifest = read_json(manifest_path)
    identity = {key: value for key, value in manifest.items() if key != "embedding_version"}
    if canonical_sha256(identity) != manifest["embedding_version"]:
        raise ValueError("External embedding manifest checksum mismatch")
    if manifest["embedding_version"] != source["embedding_version"]:
        raise ValueError("Configured external embedding version does not match")
    if source["source_sha256"] != manifest["source_sha256"] or source["matrix_sha256"] != manifest["artifacts_sha256"]["matrix.npy"]:
        raise ValueError("Configured external embedding checksums do not match manifest")
    if manifest["dimension"] != config["embedding_dimension"]:
        raise ValueError("External embedding dimension differs from configuration")
    if manifest["word_cache_version"] != config["word_cache_version"]:
        raise ValueError("External embeddings use a different public vocabulary")
    if file_sha256(word_dir / "neural_word_vocab.json") != manifest["vocabulary_sha256"]:
        raise ValueError("External embedding vocabulary checksum mismatch")
    for name, expected in manifest["artifacts_sha256"].items():
        if file_sha256(manifest_path.parent / name) != expected:
            raise ValueError(f"External embedding artifact checksum mismatch: {name}")
    matrix = np.load(manifest_path.parent / "matrix.npy", allow_pickle=False)
    vocabulary_size = len(read_json(word_dir / "neural_word_vocab.json")["word_to_id"])
    if matrix.shape != (vocabulary_size, config["embedding_dimension"]) or matrix.dtype != np.float32:
        raise ValueError("External embedding matrix has an invalid shape or dtype")
    if not np.isfinite(matrix).all() or np.count_nonzero(matrix[0]) != 0:
        raise ValueError("External embedding matrix contains invalid values or nonzero PAD")
    return torch.from_numpy(matrix), manifest
